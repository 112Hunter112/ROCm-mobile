// SPDX-License-Identifier: GPL-2.0
/*
 * nooks_gpu: per-process amdgpu state tracker built from kprobes.
 *
 * Three groups of hooks ("attach points"):
 *   A. memory    - DRM GEM create/close/VA, KFD alloc/free
 *   B. contexts  - DRM ctx ioctl, KFD create/destroy queue
 *   C. in flight - drm_sched_job_arm / drm_sched_fence_finished
 * plus two teardown hooks (DRM postclose, KFD release).
 *
 * Rules: hook where a process asks; read only UAPI structs (plus the
 * public DRM scheduler header); key objects by the open file they
 * belong to and label them with the tgid/comm that created them.
 *
 * Read it through /sys/kernel/debug/nooks_gpu/{summary,objects,stats}.
 */
#include <linux/module.h>
#include <linux/kprobes.h>
#include <linux/debugfs.h>
#include <linux/seq_file.h>
#include <linux/hashtable.h>
#include <linux/spinlock.h>
#include <linux/slab.h>
#include <linux/sched.h>
#include <linux/ktime.h>
#include <linux/string.h>
#include <uapi/linux/kfd_ioctl.h>
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <drm/gpu_scheduler.h>

#define NG_MAX_OBJS	(1 << 20)	/* hard cap so we can't eat RAM */
#define NG_SNAP		128		/* ioctl args are <= 128 bytes here */

enum ng_kind {
	NG_BUF_DRM, NG_BUF_KFD, NG_MAP, NG_CTX, NG_QUEUE, NG_JOB, NG_NKINDS
};

static const char *const ng_kind_name[NG_NKINDS] = {
	"buf_drm", "buf_kfd", "map", "ctx", "queue", "job",
};

/* One tracked object. a/b/c meaning depends on kind (see show code). */
struct ng_obj {
	struct hlist_node node;
	enum ng_kind kind;
	const void *file;	/* owning open file; NULL for jobs */
	u64 key;		/* handle, VA, ctx id, queue id, fence ptr */
	pid_t tgid;
	char comm[TASK_COMM_LEN];
	u64 a, b, c;
	u64 t_ns;		/* creation time */
	char ring[16];		/* jobs only: scheduler (ring) name */
};

static DEFINE_HASHTABLE(ng_table, 12);
static DEFINE_SPINLOCK(ng_lock);
static atomic_t ng_nobjs = ATOMIC_INIT(0);
static atomic64_t ng_dropped = ATOMIC64_INIT(0);
static atomic64_t ng_jobs_done = ATOMIC64_INIT(0);
static atomic64_t ng_jobs_err = ATOMIC64_INIT(0);

static u64 ng_hash(enum ng_kind kind, const void *file, u64 key)
{
	return ((u64)kind << 56) ^ (u64)(uintptr_t)file ^ key;
}

/* ---------- table operations (safe in atomic context) ---------- */

static struct ng_obj *ng_find_locked(enum ng_kind kind, const void *file,
				     u64 key)
{
	struct ng_obj *o;

	hash_for_each_possible(ng_table, o, node, ng_hash(kind, file, key))
		if (o->kind == kind && o->file == file && o->key == key)
			return o;
	return NULL;
}

static void ng_add(enum ng_kind kind, const void *file, u64 key,
		   u64 a, u64 b, u64 c, const char *ring)
{
	struct ng_obj *o;
	unsigned long flags;

	if (atomic_inc_return(&ng_nobjs) > NG_MAX_OBJS)
		goto drop;
	o = kzalloc(sizeof(*o), GFP_ATOMIC);	/* handlers must not sleep */
	if (!o)
		goto drop;
	o->kind = kind;
	o->file = file;
	o->key = key;
	o->tgid = current->tgid;
	get_task_comm(o->comm, current);
	o->a = a;
	o->b = b;
	o->c = c;
	o->t_ns = ktime_get_ns();
	if (ring)
		strscpy(o->ring, ring, sizeof(o->ring));

	spin_lock_irqsave(&ng_lock, flags);
	hash_add(ng_table, &o->node, ng_hash(kind, file, key));
	spin_unlock_irqrestore(&ng_lock, flags);
	return;
drop:
	atomic_dec(&ng_nobjs);
	atomic64_inc(&ng_dropped);
}

static struct ng_obj *ng_unlink_locked(struct ng_obj *o)
{
	hash_del(&o->node);
	atomic_dec(&ng_nobjs);
	return o;
}

static struct ng_obj *ng_remove(enum ng_kind kind, const void *file,
				u64 key)
{
	struct ng_obj *o;
	unsigned long flags;

	spin_lock_irqsave(&ng_lock, flags);
	o = ng_find_locked(kind, file, key);
	if (o)
		ng_unlink_locked(o);
	spin_unlock_irqrestore(&ng_lock, flags);
	return o;	/* caller frees */
}

/*
 * Remove every object of `kind` owned by `file` that matches `pred`.
 * Used for teardown (pred NULL = all) and for unmapping ranges.
 */
static void ng_remove_where(const void *file, int kind,
			    bool (*pred)(struct ng_obj *, u64, u64),
			    u64 x, u64 y)
{
	struct ng_obj *o;
	struct hlist_node *tmp;
	unsigned long flags;
	int bkt;
	HLIST_HEAD(victims);

	spin_lock_irqsave(&ng_lock, flags);
	hash_for_each_safe(ng_table, bkt, tmp, o, node) {
		if (o->file != file || (kind >= 0 && o->kind != kind))
			continue;
		if (pred && !pred(o, x, y))
			continue;
		ng_unlink_locked(o);
		hlist_add_head(&o->node, &victims);
	}
	spin_unlock_irqrestore(&ng_lock, flags);

	hlist_for_each_entry_safe(o, tmp, &victims, node)
		kfree(o);
}

static bool overlaps(struct ng_obj *o, u64 va, u64 size)
{
	return o->key < va + size && va < o->key + o->a;
}
