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

static bool maps_handle(struct ng_obj *o, u64 handle, u64 unused)
{
	return o->b == handle;
}

/* ---------- attach points A and B: ioctl handlers ---------- */

/*
 * Every hooked ioctl handler gets its argument struct already copied
 * into kernel memory by drm_ioctl()/kfd_ioctl(), which frees it only
 * after the handler returns. Some structs are unions whose outputs
 * overwrite their inputs (gem_create, ctx), so we snapshot the inputs
 * at entry and read the outputs at return.
 */
struct ng_hook;
typedef void (*ng_ok_fn)(const void *in, const void *out,
			 const void *file);

struct ng_hook {
	const char *symbol;
	int data_arg;		/* DRM handlers: arg 1; KFD handlers: arg 2 */
	int file_arg;		/* DRM: arg 2 (drm_file); KFD: arg 0 (file) */
	size_t in_size;		/* bytes of input to snapshot */
	ng_ok_fn on_ok;
	struct kretprobe rp;
	bool registered;
	atomic64_t hits;
};

struct ng_saved {
	void *data;
	const void *file;
	u8 in[NG_SNAP];
};

static int ng_entry(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct ng_hook *h = container_of(get_kretprobe(ri),
					 struct ng_hook, rp);
	struct ng_saved *s = (void *)ri->data;

	s->data = (void *)regs_get_kernel_argument(regs, h->data_arg);
	s->file = (void *)regs_get_kernel_argument(regs, h->file_arg);
	memcpy(s->in, s->data, min_t(size_t, h->in_size, NG_SNAP));
	return 0;
}

static int ng_return(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct ng_hook *h = container_of(get_kretprobe(ri),
					 struct ng_hook, rp);
	struct ng_saved *s = (void *)ri->data;

	atomic64_inc(&h->hits);
	if (regs_return_value(regs) == 0)	/* failed calls created nothing */
		h->on_ok(s->in, s->data, s->file);
	return 0;
}

/* A: DRM buffer created. bo_size must come from the entry snapshot:
 * out.handle overlaps in.bo_size in this union. */
static void on_gem_create(const void *in, const void *out, const void *file)
{
	const union drm_amdgpu_gem_create *i = in, *o = out;

	ng_add(NG_BUF_DRM, file, o->out.handle,
	       i->in.bo_size, i->in.domains, i->in.domain_flags, NULL);
}

/* A: DRM handle closed. Generic DRM ioctl, so other GPUs' closes land
 * here too; we only act if (file, handle) is one of ours. Mappings of
 * that handle in this file go with it. */
static void on_gem_close(const void *in, const void *out, const void *file)
{
	const struct drm_gem_close *i = in;
	struct ng_obj *o = ng_remove(NG_BUF_DRM, file, i->handle);

	if (o) {
		kfree(o);
		ng_remove_where(file, NG_MAP, maps_handle, i->handle, 0);
	}
}

/* A: DRM GPU virtual address map/unmap/clear/replace. */
static void on_gem_va(const void *in, const void *out, const void *file)
{
	const struct drm_amdgpu_gem_va *i = in;

	switch (i->operation) {
	case AMDGPU_VA_OP_MAP:
		ng_add(NG_MAP, file, i->va_address, i->map_size,
		       i->handle, i->flags, NULL);
		break;
	case AMDGPU_VA_OP_UNMAP:
		kfree(ng_remove(NG_MAP, file, i->va_address));
		break;
	case AMDGPU_VA_OP_CLEAR:
		ng_remove_where(file, NG_MAP, overlaps,
				i->va_address, i->map_size);
		break;
	case AMDGPU_VA_OP_REPLACE:
		ng_remove_where(file, NG_MAP, overlaps,
				i->va_address, i->map_size);
		ng_add(NG_MAP, file, i->va_address, i->map_size,
		       i->handle, i->flags, NULL);
		break;
	}
}

/* B: DRM context alloc/free. out.alloc.ctx_id overlaps in.op, so the
 * op comes from the entry snapshot. */
static void on_ctx(const void *in, const void *out, const void *file)
{
	const union drm_amdgpu_ctx *i = in, *o = out;

	if (i->in.op == AMDGPU_CTX_OP_ALLOC_CTX)
		ng_add(NG_CTX, file, o->out.alloc.ctx_id,
		       (u64)(s64)i->in.priority, i->in.flags, 0, NULL);
	else if (i->in.op == AMDGPU_CTX_OP_FREE_CTX)
		kfree(ng_remove(NG_CTX, file, i->in.ctx_id));
}

/* A: KFD buffer allocated. The VA is chosen by libhsakmt and passed
 * in, so the mapping is known at birth. */
static void on_kfd_alloc(const void *in, const void *out, const void *file)
{
	const struct kfd_ioctl_alloc_memory_of_gpu_args *o = out;

	ng_add(NG_BUF_KFD, file, o->handle, o->size, o->flags,
	       o->va_addr, NULL);
}

static void on_kfd_free(const void *in, const void *out, const void *file)
{
	const struct kfd_ioctl_free_memory_of_gpu_args *i = in;

	kfree(ng_remove(NG_BUF_KFD, file, i->handle));
}

/* B: KFD user-mode queue created (compute AQL or SDMA copy queue). */
static void on_kfd_queue_create(const void *in, const void *out,
				const void *file)
{
	const struct kfd_ioctl_create_queue_args *o = out;

	ng_add(NG_QUEUE, file, o->queue_id, o->queue_type, o->ring_size,
	       o->ring_base_address, NULL);
}

static void on_kfd_queue_destroy(const void *in, const void *out,
				 const void *file)
{
	const struct kfd_ioctl_destroy_queue_args *i = in;

	kfree(ng_remove(NG_QUEUE, file, i->queue_id));
}

#define DRM_HOOK(sym, type, fn) \
	{ .symbol = sym, .data_arg = 1, .file_arg = 2, \
	  .in_size = sizeof(type), .on_ok = fn }
#define KFD_HOOK(sym, type, fn) \
	{ .symbol = sym, .data_arg = 2, .file_arg = 0, \
	  .in_size = sizeof(type), .on_ok = fn }

static struct ng_hook ng_hooks[] = {
	DRM_HOOK("amdgpu_gem_create_ioctl", union drm_amdgpu_gem_create,
		 on_gem_create),
	DRM_HOOK("drm_gem_close_ioctl", struct drm_gem_close, on_gem_close),
	DRM_HOOK("amdgpu_gem_va_ioctl", struct drm_amdgpu_gem_va, on_gem_va),
	DRM_HOOK("amdgpu_ctx_ioctl", union drm_amdgpu_ctx, on_ctx),
	KFD_HOOK("kfd_ioctl_alloc_memory_of_gpu",
		 struct kfd_ioctl_alloc_memory_of_gpu_args, on_kfd_alloc),
	KFD_HOOK("kfd_ioctl_free_memory_of_gpu",
		 struct kfd_ioctl_free_memory_of_gpu_args, on_kfd_free),
	KFD_HOOK("kfd_ioctl_create_queue",
		 struct kfd_ioctl_create_queue_args, on_kfd_queue_create),
	KFD_HOOK("kfd_ioctl_destroy_queue",
		 struct kfd_ioctl_destroy_queue_args, on_kfd_queue_destroy),
};

/* ---------- attach point C: GPU scheduler (graphics jobs) ---------- */

/* drm_sched_job_arm(job) sets job->sched and job->s_fence's seqno, so
 * read them on return. For an AMDGPU_CS submission this runs inside the
 * ioctl, i.e. as the submitting process. */
static int arm_entry(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	*(struct drm_sched_job **)ri->data =
		(void *)regs_get_kernel_argument(regs, 0);
	return 0;
}

static atomic64_t arm_hits = ATOMIC64_INIT(0);

static int arm_return(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct drm_sched_job *job = *(struct drm_sched_job **)ri->data;

	atomic64_inc(&arm_hits);
	if (current->flags & PF_KTHREAD)	/* driver-internal work */
		return 0;
	ng_add(NG_JOB, NULL, (u64)(uintptr_t)job->s_fence, 0, 0, 0,
	       job->sched ? job->sched->name : "?");
	return 0;
}

static struct kretprobe arm_rp = {
	.kp.symbol_name = "drm_sched_job_arm",
	.entry_handler = arm_entry,
	.handler = arm_return,
	.data_size = sizeof(struct drm_sched_job *),
	.maxactive = 64,
};

/* drm_sched_fence_finished(fence, result) may run in interrupt context
 * (fence callback), where `current` is meaningless. We match by fence
 * pointer, recorded when the job was armed. */
static int fin_pre(struct kprobe *p, struct pt_regs *regs)
{
	u64 fence = (u64)regs_get_kernel_argument(regs, 0);
	int result = (int)regs_get_kernel_argument(regs, 1);
	struct ng_obj *o = ng_remove(NG_JOB, NULL, fence);

	if (o) {
		atomic64_inc(result ? &ng_jobs_err : &ng_jobs_done);
		kfree(o);
	}
	return 0;
}

static struct kprobe fin_kp = {
	.symbol_name = "drm_sched_fence_finished",
	.pre_handler = fin_pre,
};

/* ---------- teardown: the open file is going away ---------- */

/* amdgpu_driver_postclose_kms(dev, drm_file): last close of a render
 * node file. The kernel frees every handle, mapping and context of that
 * file without any ioctl, so we drop them all. */
static int postclose_pre(struct kprobe *p, struct pt_regs *regs)
{
	ng_remove_where((void *)regs_get_kernel_argument(regs, 1),
			-1, NULL, 0, 0);
	return 0;
}

/* kfd_release(inode, file): last close of /dev/kfd for this file. */
static int kfd_release_pre(struct kprobe *p, struct pt_regs *regs)
{
	ng_remove_where((void *)regs_get_kernel_argument(regs, 1),
			-1, NULL, 0, 0);
	return 0;
}

static struct kprobe postclose_kp = {
	.symbol_name = "amdgpu_driver_postclose_kms",
	.pre_handler = postclose_pre,
};

static struct kprobe kfd_release_kp = {
	.symbol_name = "kfd_release",
	.pre_handler = kfd_release_pre,
};

static struct kprobe *ng_kprobes[] = {
	&fin_kp, &postclose_kp, &kfd_release_kp,
};
static bool ng_kp_ok[ARRAY_SIZE(ng_kprobes)];
static bool arm_ok;

/* ---------- debugfs ---------- */

struct ng_sum {
	pid_t tgid;
	char comm[TASK_COMM_LEN];
	u64 n[NG_NKINDS];
	u64 vram, gtt;
};

#define NG_MAX_PROCS 64

static int summary_show(struct seq_file *m, void *v)
{
	struct ng_sum *sum;
	struct ng_obj *o;
	unsigned long flags;
	int bkt, i, n = 0;

	sum = kcalloc(NG_MAX_PROCS, sizeof(*sum), GFP_KERNEL);
	if (!sum)
		return -ENOMEM;

	spin_lock_irqsave(&ng_lock, flags);
	hash_for_each(ng_table, bkt, o, node) {
		for (i = 0; i < n && sum[i].tgid != o->tgid; i++)
			;
		if (i == n) {
			if (n == NG_MAX_PROCS)
				continue;
			sum[n].tgid = o->tgid;
			memcpy(sum[n].comm, o->comm, TASK_COMM_LEN);
			n++;
		}
		sum[i].n[o->kind]++;
		if (o->kind == NG_BUF_DRM) {
			if (o->b & AMDGPU_GEM_DOMAIN_VRAM)
				sum[i].vram += o->a;
			else if (o->b & AMDGPU_GEM_DOMAIN_GTT)
				sum[i].gtt += o->a;
		} else if (o->kind == NG_BUF_KFD) {
			if (o->b & KFD_IOC_ALLOC_MEM_FLAGS_VRAM)
				sum[i].vram += o->a;
			else if (o->b & KFD_IOC_ALLOC_MEM_FLAGS_GTT)
				sum[i].gtt += o->a;
		}
	}
	spin_unlock_irqrestore(&ng_lock, flags);

	seq_printf(m, "%-7s %-16s %6s %6s %9s %8s %5s %5s %6s %8s\n",
		   "tgid", "comm", "bufD", "bufK", "vram_MiB", "gtt_MiB",
		   "maps", "ctxs", "queues", "inflight");
	for (i = 0; i < n; i++)
		seq_printf(m,
			   "%-7d %-16s %6llu %6llu %9llu %8llu %5llu %5llu %6llu %8llu\n",
			   sum[i].tgid, sum[i].comm, sum[i].n[NG_BUF_DRM],
			   sum[i].n[NG_BUF_KFD], sum[i].vram >> 20,
			   sum[i].gtt >> 20, sum[i].n[NG_MAP],
			   sum[i].n[NG_CTX], sum[i].n[NG_QUEUE],
			   sum[i].n[NG_JOB]);
	kfree(sum);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(summary);

static int objects_show(struct seq_file *m, void *v)
{
	struct ng_obj *o;
	unsigned long flags;
	u64 now = ktime_get_ns();
	int bkt;

	seq_puts(m, "kind     tgid    comm             key                a                  b                  c                  age_ms\n");
	spin_lock_irqsave(&ng_lock, flags);
	hash_for_each(ng_table, bkt, o, node)
		seq_printf(m, "%-8s %-7d %-16s 0x%-16llx 0x%-16llx 0x%-16llx 0x%-16llx %llu %s\n",
			   ng_kind_name[o->kind], o->tgid, o->comm, o->key,
			   o->a, o->b, o->c, (now - o->t_ns) / NSEC_PER_MSEC,
			   o->ring);
	spin_unlock_irqrestore(&ng_lock, flags);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(objects);

static int stats_show(struct seq_file *m, void *v)
{
	int i;

	seq_puts(m, "hook                              registered  hits      nmissed\n");
	for (i = 0; i < ARRAY_SIZE(ng_hooks); i++)
		seq_printf(m, "%-33s %-11s %-9lld %d\n", ng_hooks[i].symbol,
			   ng_hooks[i].registered ? "yes" : "NO",
			   atomic64_read(&ng_hooks[i].hits),
			   ng_hooks[i].rp.nmissed);
	seq_printf(m, "%-33s %-11s %-9lld %d\n", "drm_sched_job_arm",
		   arm_ok ? "yes" : "NO", atomic64_read(&arm_hits),
		   arm_rp.nmissed);
	for (i = 0; i < ARRAY_SIZE(ng_kprobes); i++)
		seq_printf(m, "%-33s %-11s %-9s %lu\n", ng_kprobes[i]->symbol_name,
			   ng_kp_ok[i] ? "yes" : "NO", "-", ng_kprobes[i]->nmissed);
	seq_printf(m, "objects=%d dropped=%lld jobs_done=%lld jobs_err=%lld\n",
		   atomic_read(&ng_nobjs), atomic64_read(&ng_dropped),
		   atomic64_read(&ng_jobs_done), atomic64_read(&ng_jobs_err));
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(stats);

/* ---------- load / unload ---------- */

static struct dentry *ng_dir;

static int __init ng_init(void)
{
	int i, r, ok = 0;

	for (i = 0; i < ARRAY_SIZE(ng_hooks); i++) {
		struct ng_hook *h = &ng_hooks[i];

		h->rp.kp.symbol_name = h->symbol;
		h->rp.entry_handler = ng_entry;
		h->rp.handler = ng_return;
		h->rp.data_size = sizeof(struct ng_saved);
		h->rp.maxactive = 64;	/* ioctls can sleep while "active" */
		r = register_kretprobe(&h->rp);
		h->registered = (r == 0);
		if (r)
			pr_warn("nooks_gpu: %s not hooked (%d)\n", h->symbol, r);
		else
			ok++;
	}
	arm_ok = register_kretprobe(&arm_rp) == 0;
	for (i = 0; i < ARRAY_SIZE(ng_kprobes); i++) {
		ng_kp_ok[i] = register_kprobe(ng_kprobes[i]) == 0;
		if (!ng_kp_ok[i])
			pr_warn("nooks_gpu: %s not hooked\n",
				ng_kprobes[i]->symbol_name);
	}
	if (!ok && !arm_ok) {
		pr_err("nooks_gpu: nothing hooked; is amdgpu loaded?\n");
		return -ENOENT;
	}

	ng_dir = debugfs_create_dir("nooks_gpu", NULL);
	debugfs_create_file("summary", 0400, ng_dir, NULL, &summary_fops);
	debugfs_create_file("objects", 0400, ng_dir, NULL, &objects_fops);
	debugfs_create_file("stats", 0400, ng_dir, NULL, &stats_fops);
	pr_info("nooks_gpu: loaded, %d/%zu ioctl hooks\n", ok,
		ARRAY_SIZE(ng_hooks));
	return 0;
}

static void __exit ng_exit(void)
{
	struct ng_obj *o;
	struct hlist_node *tmp;
	int i, bkt;

	debugfs_remove_recursive(ng_dir);
	/* unregistering waits until no handler is still running */
	for (i = 0; i < ARRAY_SIZE(ng_hooks); i++)
		if (ng_hooks[i].registered)
			unregister_kretprobe(&ng_hooks[i].rp);
	if (arm_ok)
		unregister_kretprobe(&arm_rp);
	for (i = 0; i < ARRAY_SIZE(ng_kprobes); i++)
		if (ng_kp_ok[i])
			unregister_kprobe(ng_kprobes[i]);

	hash_for_each_safe(ng_table, bkt, tmp, o, node) {
		hash_del(&o->node);
		kfree(o);
	}
	pr_info("nooks_gpu: unloaded\n");
}

module_init(ng_init);
module_exit(ng_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Per-process amdgpu state tracker (Nooks-GPU)");
