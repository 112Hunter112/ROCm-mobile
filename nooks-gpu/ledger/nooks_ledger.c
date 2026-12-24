// SPDX-License-Identifier: GPL-2.0
/*
 * nooks_ledger: per-handle ledger of amdgpu state, built from kprobes.
 *
 * Where nooks_gpu counts events, this module keeps one record per live
 * object, which is what a replay-based recovery needs:
 *   A. memory    - DRM GEM create/userptr/import/close/VA, KFD alloc/import/free
 *   B. contexts  - DRM ctx ioctl, KFD create/update/destroy queue
 *   C. in flight - drm_sched_job_arm / fence_finished / job_cleanup
 * plus teardown hooks (DRM file release, KFD process exit) and GPU reset.
 *
 * Rules: hook where a process asks; read only UAPI structs plus public DRM
 * headers; key objects by their owner, as the kernel does (the open file for
 * DRM, the kfd_process for KFD), and label them with the tgid/comm that
 * created them. Owners are only compared, never dereferenced.
 *
 * Read it through /sys/kernel/debug/nooks_ledger/{summary,objects,resets,
 * stats}. "objects" is tab separated and meant for tools.
 */
#include <linux/module.h>
#include <linux/kprobes.h>
#include <linux/debugfs.h>
#include <linux/device.h>
#include <linux/dma-fence.h>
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
#include <drm/drm_mode.h>
#include <drm/drm_device.h>
#include <drm/drm_drv.h>
#include <drm/gpu_scheduler.h>

#define NL_MAX_OBJS	(1 << 20)	/* hard cap so we can't eat RAM */
#define NL_SNAP		128		/* hooked ioctl args all fit; checked at build */
#define NL_MAX_PROCS	64
#define NL_MAX_RESETS	32
#define NL_ANY_TIME	U64_MAX

enum nl_kind {
	NL_BUF_DRM, NL_USERPTR, NL_IMPORT, NL_BUF_KFD,
	NL_MAP, NL_CTX, NL_QUEUE, NL_JOB, NL_NKINDS
};

static const char *const nl_kind_name[NL_NKINDS] = {
	"buf_drm", "userptr", "import", "buf_kfd",
	"map", "ctx", "queue", "job",
};

/*
 * One tracked object. Meaning of a/b/c/d by kind:
 *   buf_drm  size, domains, domain flags, -
 *   userptr  size, CPU address, flags, -
 *   import   size (0 = unknown), -, GPU VA and gpu_id (KFD only)
 *   buf_kfd  size, flags, GPU VA, gpu_id
 *   map      size, GEM handle (0 = PRT), flags, offset in buffer
 *   ctx      priority, flags, -, -
 *   queue    type, ring size, ring base, gpu_id
 */
struct nl_obj {
	struct hlist_node node;		/* nl_table, by kind+owner+key */
	struct hlist_node own;		/* nl_owned, by owner */
	enum nl_kind kind;
	const void *owner;	/* drm_file or kfd_process; NULL for jobs */
	const void *mm;		/* KFD only: address space of the process */
	u64 key;		/* handle, VA, ctx id, queue id, fence ptr */
	pid_t tgid;
	char comm[TASK_COMM_LEN];
	u64 a, b, c, d;
	u64 t_ns;		/* creation time */
	u64 generation;		/* monotonic within one module instance */
	char ring[16];		/* jobs only: scheduler (ring) name */
};

struct nl_reset {
	u64 t_ns;
	const char *source;	/* which driver path reported it */
	pid_t tgid;
	char comm[TASK_COMM_LEN];
	int live[NL_NKINDS];
};

static DEFINE_HASHTABLE(nl_table, 12);
static DEFINE_HASHTABLE(nl_owned, 10);
static DEFINE_SPINLOCK(nl_lock);	/* both tables, nl_resets, nl_nresets */
static struct nl_reset nl_resets[NL_MAX_RESETS];
static u64 nl_nresets;
static u64 nl_generation;	/* assigned under nl_lock */
static u64 nl_instance_ns;

static atomic_t nl_nobjs = ATOMIC_INIT(0);
static atomic_t nl_live[NL_NKINDS];
static atomic64_t nl_dropped = ATOMIC64_INIT(0);
static atomic64_t nl_replaced = ATOMIC64_INIT(0);
static atomic64_t nl_unknown = ATOMIC64_INIT(0);
static atomic64_t nl_jobs_done = ATOMIC64_INIT(0);
static atomic64_t nl_jobs_err = ATOMIC64_INIT(0);
static atomic64_t nl_jobs_late = ATOMIC64_INIT(0);
static atomic64_t nl_jobs_aborted = ATOMIC64_INIT(0);

static u64 nl_hash(enum nl_kind kind, const void *owner, u64 key)
{
	return ((u64)kind << 56) ^ (u64)(uintptr_t)owner ^ key;
}

/* ---------- table operations (safe in atomic context) ---------- */

static struct nl_obj *nl_find_locked(enum nl_kind kind, const void *owner,
				     u64 key)
{
	struct nl_obj *o;

	hash_for_each_possible(nl_table, o, node, nl_hash(kind, owner, key))
		if (o->kind == kind && o->owner == owner && o->key == key)
			return o;
	return NULL;
}

static void nl_link_locked(struct nl_obj *o)
{
	if (!o->generation)
		o->generation = ++nl_generation;
	hash_add(nl_table, &o->node, nl_hash(o->kind, o->owner, o->key));
	if (o->owner)
		hash_add(nl_owned, &o->own, (u64)(uintptr_t)o->owner);
	atomic_inc(&nl_live[o->kind]);
	atomic_inc(&nl_nobjs);
}

static void nl_unlink_locked(struct nl_obj *o)
{
	hash_del(&o->node);
	if (o->owner)
		hash_del(&o->own);
	atomic_dec(&nl_live[o->kind]);
	atomic_dec(&nl_nobjs);
}

static void nl_free_list(struct hlist_head *victims)
{
	struct nl_obj *o;
	struct hlist_node *tmp;

	hlist_for_each_entry_safe(o, tmp, victims, node)
		kfree(o);
}

/* Takes ownership of @o. A stale record with the same key is replaced. */
static void nl_insert(struct nl_obj *o)
{
	struct nl_obj *old;
	unsigned long flags;

	/* Check the cap under the lock. A replacement never needs a new slot. */
	spin_lock_irqsave(&nl_lock, flags);
	old = nl_find_locked(o->kind, o->owner, o->key);
	if (!old && atomic_read(&nl_nobjs) >= NL_MAX_OBJS) {
		spin_unlock_irqrestore(&nl_lock, flags);
		atomic64_inc(&nl_dropped);
		kfree(o);
		return;
	}
	if (old)
		nl_unlink_locked(old);
	nl_link_locked(o);
	spin_unlock_irqrestore(&nl_lock, flags);

	if (old)
		atomic64_inc(&nl_replaced);
	kfree(old);
}

static struct nl_obj *nl_new(enum nl_kind kind, const void *owner, u64 key,
			     u64 a, u64 b, u64 c, u64 d)
{
	struct nl_obj *o;

	o = kzalloc(sizeof(*o), GFP_ATOMIC);	/* handlers must not sleep */
	if (!o) {
		atomic64_inc(&nl_dropped);
		return NULL;
	}
	o->kind = kind;
	o->owner = owner;
	o->key = key;
	o->tgid = current->tgid;
	/* The leader's name is the process name; threads rename themselves. */
	strscpy(o->comm, current->group_leader->comm, sizeof(o->comm));
	o->a = a;
	o->b = b;
	o->c = c;
	o->d = d;
	o->t_ns = ktime_get_ns();
	return o;
}

static void nl_add(enum nl_kind kind, const void *owner, u64 key,
		   u64 a, u64 b, u64 c, u64 d)
{
	struct nl_obj *o = nl_new(kind, owner, key, a, b, c, d);

	if (o)
		nl_insert(o);
}

/* KFD state dies with its address space, so remember which one it is. */
static void nl_add_kfd(enum nl_kind kind, const void *process, u64 key,
		       u64 a, u64 b, u64 c, u64 d)
{
	struct nl_obj *o = nl_new(kind, process, key, a, b, c, d);

	if (!o)
		return;
	o->mm = current->mm;
	nl_insert(o);
}

/*
 * Forget one object, if it was recorded no later than @before. Return
 * handlers run after the kernel has already recycled a key, so another
 * thread may have re-created it; its newer record must survive. Returns
 * whether the key was known at all.
 */
static bool nl_forget(enum nl_kind kind, const void *owner, u64 key, u64 before)
{
	struct nl_obj *o;
	unsigned long flags;
	bool known;

	spin_lock_irqsave(&nl_lock, flags);
	o = nl_find_locked(kind, owner, key);
	known = o != NULL;
	if (o && o->t_ns > before)
		o = NULL;
	if (o)
		nl_unlink_locked(o);
	spin_unlock_irqrestore(&nl_lock, flags);

	kfree(o);
	return known;
}

/* Drop everything @owner has: the kernel is tearing it down. */
static void nl_forget_owner(const void *owner)
{
	struct nl_obj *o;
	struct hlist_node *tmp;
	unsigned long flags;
	HLIST_HEAD(victims);

	if (!owner)
		return;
	spin_lock_irqsave(&nl_lock, flags);
	hash_for_each_possible_safe(nl_owned, o, tmp, own,
				    (u64)(uintptr_t)owner) {
		if (o->owner != owner)
			continue;
		nl_unlink_locked(o);
		hlist_add_head(&o->node, &victims);
	}
	spin_unlock_irqrestore(&nl_lock, flags);
	nl_free_list(&victims);
}

/* Drop all KFD state of an exiting address space. Runs once per process. */
static void nl_forget_mm(const void *mm)
{
	struct nl_obj *o;
	struct hlist_node *tmp;
	unsigned long flags;
	int bkt;
	HLIST_HEAD(victims);

	if (!mm)
		return;
	for (bkt = 0; bkt < HASH_SIZE(nl_owned); bkt++) {
		spin_lock_irqsave(&nl_lock, flags);
		hlist_for_each_entry_safe(o, tmp, &nl_owned[bkt], own) {
			if (o->mm != mm)
				continue;
			nl_unlink_locked(o);
			hlist_add_head(&o->node, &victims);
		}
		spin_unlock_irqrestore(&nl_lock, flags);
	}
	nl_free_list(&victims);
}

/* Drop a GEM handle, whatever made it, together with its mappings. */
static bool nl_forget_gem(const void *file, u64 handle)
{
	struct nl_obj *o;
	struct hlist_node *tmp;
	unsigned long flags;
	bool known = false;
	HLIST_HEAD(victims);

	spin_lock_irqsave(&nl_lock, flags);
	hash_for_each_possible_safe(nl_owned, o, tmp, own,
				    (u64)(uintptr_t)file) {
		bool gem = o->kind == NL_BUF_DRM || o->kind == NL_USERPTR ||
			   o->kind == NL_IMPORT;

		if (o->owner != file)
			continue;
		if (!(gem && o->key == handle) &&
		    !(o->kind == NL_MAP && o->b == handle))
			continue;
		known |= gem;
		nl_unlink_locked(o);
		hlist_add_head(&o->node, &victims);
	}
	spin_unlock_irqrestore(&nl_lock, flags);
	nl_free_list(&victims);
	return known;
}

/*
 * Clear [va, va + size). Like amdgpu_vm_bo_clear_mappings(), a mapping that
 * sticks out of the range keeps its uncovered head and tail. All under one
 * lock hold, so nobody sees a mapping missing halfway through.
 */
static void nl_clear_range(const void *file, u64 va, u64 size, u64 before)
{
	struct nl_obj *o, *spare;
	struct hlist_node *tmp;
	unsigned long flags;
	u64 end = va + size;
	HLIST_HEAD(victims);

	/* Mappings don't overlap, so at most one sticks out on both sides. */
	spare = kzalloc(sizeof(*spare), GFP_ATOMIC);

	spin_lock_irqsave(&nl_lock, flags);
	hash_for_each_possible_safe(nl_owned, o, tmp, own,
				    (u64)(uintptr_t)file) {
		u64 o_end = o->key + o->a;

		if (o->kind != NL_MAP || o->owner != file || o->t_ns > before)
			continue;
		if (o->key >= end || va >= o_end)
			continue;

		nl_unlink_locked(o);
		if (o->key < va && o_end > end) {
			/* Reserve one slot for the head that we just unlinked. */
			if (spare && atomic_read(&nl_nobjs) < NL_MAX_OBJS - 1) {
				*spare = *o;
				spare->generation = 0;
				spare->d += end - o->key;
				spare->key = end;
				spare->a = o_end - end;
				nl_link_locked(spare);
				spare = NULL;
			} else {
				atomic64_inc(&nl_dropped);
			}
		}
		if (o->key < va) {
			o->a = va - o->key;
			nl_link_locked(o);
		} else if (o_end > end) {
			o->d += end - o->key;
			o->key = end;
			o->a = o_end - end;
			nl_link_locked(o);
		} else {
			hlist_add_head(&o->node, &victims);
		}
	}
	spin_unlock_irqrestore(&nl_lock, flags);

	kfree(spare);
	nl_free_list(&victims);
}

/* ---------- attach points A and B: ioctl handlers ---------- */

/*
 * Every hooked ioctl handler gets its argument struct already copied into
 * kernel memory by drm_ioctl()/kfd_ioctl(), which frees it only after the
 * handler returns. Some structs are unions whose outputs overwrite their
 * inputs (gem_create, ctx), so we snapshot the inputs at entry and read the
 * outputs at return.
 */
struct nl_call {
	const void *out;	/* live argument struct, valid at return */
	const void *owner;
	u64 t_entry;
	bool known;		/* set by on_enter */
	u8 in[NL_SNAP] __aligned(8);
};

struct nl_hook {
	const char *symbol;
	int data_arg;		/* DRM handlers: arg 1; KFD handlers: arg 2 */
	int owner_arg;		/* DRM: arg 2 (drm_file); KFD: arg 1 (process) */
	bool any_drm;		/* DRM core handler, shared by all drivers */
	size_t in_size;		/* bytes of input to snapshot */
	void (*on_enter)(struct nl_call *call);	/* optional */
	void (*on_ok)(const struct nl_call *call);
	struct kretprobe rp;
	bool registered;
	atomic64_t hits;
};

static bool nl_is_amdgpu(const struct drm_device *dev)
{
	return dev && dev->driver && dev->driver->name &&
	       !strcmp(dev->driver->name, "amdgpu");
}

static int nl_entry(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct nl_hook *h = container_of(get_kretprobe(ri),
					 struct nl_hook, rp);
	struct nl_call *call = (void *)ri->data;

	if (h->any_drm &&
	    !nl_is_amdgpu((void *)regs_get_kernel_argument(regs, 0)))
		return 1;	/* someone else's GPU: skip the return probe */

	call->out = (void *)regs_get_kernel_argument(regs, h->data_arg);
	call->owner = (void *)regs_get_kernel_argument(regs, h->owner_arg);
	call->t_entry = ktime_get_ns();
	memcpy(call->in, call->out, h->in_size);
	if (h->on_enter)
		h->on_enter(call);
	return 0;
}

static int nl_return(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct nl_hook *h = container_of(get_kretprobe(ri),
					 struct nl_hook, rp);

	atomic64_inc(&h->hits);
	if ((int)regs_return_value(regs) == 0)	/* failures created nothing */
		h->on_ok((void *)ri->data);
	return 0;
}

/* bo_size comes from the snapshot: out.handle overlaps in.bo_size. */
static void on_gem_create(const struct nl_call *call)
{
	const union drm_amdgpu_gem_create *i = (void *)call->in;
	const union drm_amdgpu_gem_create *o = call->out;

	nl_add(NL_BUF_DRM, call->owner, o->out.handle, i->in.bo_size,
	       i->in.domains, i->in.domain_flags, 0);
}

static void on_gem_userptr(const struct nl_call *call)
{
	const struct drm_amdgpu_gem_userptr *o = call->out;

	nl_add(NL_USERPTR, call->owner, o->handle, o->size, o->addr,
	       o->flags, 0);
}

/*
 * A dma-buf fd became a handle. Importing a buffer this file already owns
 * returns the existing handle, so keep the better record if there is one.
 */
static void on_prime_import(const struct nl_call *call)
{
	const struct drm_prime_handle *o = call->out;
	unsigned long flags;
	bool known;

	spin_lock_irqsave(&nl_lock, flags);
	known = nl_find_locked(NL_BUF_DRM, call->owner, o->handle) ||
		nl_find_locked(NL_USERPTR, call->owner, o->handle) ||
		nl_find_locked(NL_IMPORT, call->owner, o->handle);
	spin_unlock_irqrestore(&nl_lock, flags);

	if (!known)
		nl_add(NL_IMPORT, call->owner, o->handle, 0, 0, 0, 0);
}

/* Opening a buffer by its global name always makes a new handle. */
static void on_gem_open(const struct nl_call *call)
{
	const struct drm_gem_open *o = call->out;

	nl_add(NL_IMPORT, call->owner, o->handle, o->size, 0, 0, 0);
}

/* Scanout buffer made through the generic dumb-buffer ioctl. */
static void on_dumb_create(const struct nl_call *call)
{
	const struct drm_mode_create_dumb *o = call->out;

	nl_add(NL_BUF_DRM, call->owner, o->handle, o->size, 0, 0, 0);
}

/*
 * Retire the handle on entry: once the kernel frees it, another thread can
 * get the same number for a different kind of buffer. Closing only fails for
 * a handle that isn't there, so acting early loses nothing.
 */
static void on_gem_close_enter(struct nl_call *call)
{
	const struct drm_gem_close *i = (void *)call->in;

	call->known = nl_forget_gem(call->owner, i->handle);
}

static void on_gem_close(const struct nl_call *call)
{
	if (!call->known)
		atomic64_inc(&nl_unknown);
}

/* GPU virtual address map/unmap/clear/replace. The handler canonicalizes
 * va_address in place, so read it back from the live struct. */
static void on_gem_va(const struct nl_call *call)
{
	const struct drm_amdgpu_gem_va *o = call->out;
	u64 handle = o->flags & AMDGPU_VM_PAGE_PRT ? 0 : o->handle;

	switch (o->operation) {
	case AMDGPU_VA_OP_UNMAP:
		if (!nl_forget(NL_MAP, call->owner, o->va_address,
			       call->t_entry))
			atomic64_inc(&nl_unknown);
		break;
	case AMDGPU_VA_OP_CLEAR:
		nl_clear_range(call->owner, o->va_address, o->map_size,
			       call->t_entry);
		break;
	case AMDGPU_VA_OP_REPLACE:
		nl_clear_range(call->owner, o->va_address, o->map_size,
			       call->t_entry);
		fallthrough;
	case AMDGPU_VA_OP_MAP:
		nl_add(NL_MAP, call->owner, o->va_address, o->map_size,
		       handle, o->flags, o->offset_in_bo);
		break;
	}
}

/* out.alloc.ctx_id overlaps in.op, so the op comes from the snapshot. */
static void on_ctx(const struct nl_call *call)
{
	const union drm_amdgpu_ctx *i = (void *)call->in;
	const union drm_amdgpu_ctx *o = call->out;

	if (i->in.op == AMDGPU_CTX_OP_ALLOC_CTX)
		nl_add(NL_CTX, call->owner, o->out.alloc.ctx_id,
		       (u64)(s64)i->in.priority, i->in.flags, 0, 0);
	else if (i->in.op == AMDGPU_CTX_OP_FREE_CTX &&
		 !nl_forget(NL_CTX, call->owner, i->in.ctx_id, call->t_entry))
		atomic64_inc(&nl_unknown);
}

/* The VA is chosen by libhsakmt and passed in, so it is known at birth. */
static void on_kfd_alloc(const struct nl_call *call)
{
	const struct kfd_ioctl_alloc_memory_of_gpu_args *o = call->out;

	nl_add_kfd(NL_BUF_KFD, call->owner, o->handle, o->size, o->flags,
	       o->va_addr, o->gpu_id);
}

static void on_kfd_free(const struct nl_call *call)
{
	const struct kfd_ioctl_free_memory_of_gpu_args *i = (void *)call->in;

	if (!nl_forget(NL_BUF_KFD, call->owner, i->handle, call->t_entry) &&
	    !nl_forget(NL_IMPORT, call->owner, i->handle, call->t_entry))
		atomic64_inc(&nl_unknown);
}

static void on_kfd_import(const struct nl_call *call)
{
	const struct kfd_ioctl_import_dmabuf_args *o = call->out;

	nl_add_kfd(NL_IMPORT, call->owner, o->handle, 0, 0, o->va_addr,
		   o->gpu_id);
}

static void on_kfd_queue_create(const struct nl_call *call)
{
	const struct kfd_ioctl_create_queue_args *o = call->out;

	nl_add_kfd(NL_QUEUE, call->owner, o->queue_id, o->queue_type,
	       o->ring_size, o->ring_base_address, o->gpu_id);
}

/* The ring can be moved or resized; a replay needs the current one. */
static void on_kfd_queue_update(const struct nl_call *call)
{
	const struct kfd_ioctl_update_queue_args *i = (void *)call->in;
	struct nl_obj *o;
	unsigned long flags;

	spin_lock_irqsave(&nl_lock, flags);
	o = nl_find_locked(NL_QUEUE, call->owner, i->queue_id);
	if (o) {
		o->b = i->ring_size;
		o->c = i->ring_base_address;
	}
	spin_unlock_irqrestore(&nl_lock, flags);
}

static void on_kfd_queue_destroy(const struct nl_call *call)
{
	const struct kfd_ioctl_destroy_queue_args *i = (void *)call->in;

	if (!nl_forget(NL_QUEUE, call->owner, i->queue_id, call->t_entry))
		atomic64_inc(&nl_unknown);
}

#define NL_IN_SIZE(type) \
	(sizeof(type) + BUILD_BUG_ON_ZERO(sizeof(type) > NL_SNAP))
#define DRM_HOOK(sym, type, fn) \
	{ .symbol = sym, .data_arg = 1, .owner_arg = 2, \
	  .in_size = NL_IN_SIZE(type), .on_ok = fn }
#define DRM_CORE_HOOK(sym, type, fn) \
	{ .symbol = sym, .data_arg = 1, .owner_arg = 2, .any_drm = true, \
	  .in_size = NL_IN_SIZE(type), .on_ok = fn }
#define KFD_HOOK(sym, type, fn) \
	{ .symbol = sym, .data_arg = 2, .owner_arg = 1, \
	  .in_size = NL_IN_SIZE(type), .on_ok = fn }

static struct nl_hook nl_hooks[] = {
	DRM_HOOK("amdgpu_gem_create_ioctl", union drm_amdgpu_gem_create,
		 on_gem_create),
	DRM_HOOK("amdgpu_gem_userptr_ioctl", struct drm_amdgpu_gem_userptr,
		 on_gem_userptr),
	DRM_CORE_HOOK("drm_prime_fd_to_handle_ioctl", struct drm_prime_handle,
		      on_prime_import),
	DRM_CORE_HOOK("drm_gem_open_ioctl", struct drm_gem_open, on_gem_open),
	/* amdgpu_mode_dumb_create(drm_file, dev, args) */
	{ .symbol = "amdgpu_mode_dumb_create", .data_arg = 2, .owner_arg = 0,
	  .in_size = NL_IN_SIZE(struct drm_mode_create_dumb),
	  .on_ok = on_dumb_create },
	{ .symbol = "drm_gem_close_ioctl", .data_arg = 1, .owner_arg = 2,
	  .any_drm = true, .in_size = NL_IN_SIZE(struct drm_gem_close),
	  .on_enter = on_gem_close_enter, .on_ok = on_gem_close },
	DRM_HOOK("amdgpu_gem_va_ioctl", struct drm_amdgpu_gem_va, on_gem_va),
	DRM_HOOK("amdgpu_ctx_ioctl", union drm_amdgpu_ctx, on_ctx),
	KFD_HOOK("kfd_ioctl_alloc_memory_of_gpu",
		 struct kfd_ioctl_alloc_memory_of_gpu_args, on_kfd_alloc),
	KFD_HOOK("kfd_ioctl_free_memory_of_gpu",
		 struct kfd_ioctl_free_memory_of_gpu_args, on_kfd_free),
	KFD_HOOK("kfd_ioctl_import_dmabuf",
		 struct kfd_ioctl_import_dmabuf_args, on_kfd_import),
	KFD_HOOK("kfd_ioctl_create_queue",
		 struct kfd_ioctl_create_queue_args, on_kfd_queue_create),
	KFD_HOOK("kfd_ioctl_update_queue",
		 struct kfd_ioctl_update_queue_args, on_kfd_queue_update),
	KFD_HOOK("kfd_ioctl_destroy_queue",
		 struct kfd_ioctl_destroy_queue_args, on_kfd_queue_destroy),
};

/* ---------- attach point C: GPU scheduler (graphics jobs) ---------- */

/*
 * drm_sched_job_arm(job) sets job->sched, so read it on return. For an
 * AMDGPU_CS submission this runs inside the ioctl, as the submitter.
 */
static int arm_entry(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	if (current->flags & PF_KTHREAD)	/* driver-internal work */
		return 1;
	*(struct drm_sched_job **)ri->data =
		(void *)regs_get_kernel_argument(regs, 0);
	return 0;
}

static atomic64_t arm_hits = ATOMIC64_INIT(0);

static int arm_return(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct drm_sched_job *job = *(struct drm_sched_job **)ri->data;
	struct nl_obj *o;

	if (!job->sched || !job->sched->dev ||
	    strcmp(dev_driver_string(job->sched->dev), "amdgpu"))
		return 0;
	atomic64_inc(&arm_hits);
	o = nl_new(NL_JOB, NULL, (u64)(uintptr_t)job->s_fence, 0, 0, 0, 0);
	if (!o)
		return 0;
	strscpy(o->ring, job->sched->name, sizeof(o->ring));
	nl_insert(o);
	return 0;
}

static struct kretprobe arm_rp = {
	.kp.symbol_name = "drm_sched_job_arm",
	.entry_handler = arm_entry,
	.handler = arm_return,
	.data_size = sizeof(struct drm_sched_job *),
	.maxactive = 64,
};

/*
 * drm_sched_fence_finished(fence, result) may run in interrupt context,
 * where `current` is meaningless. Match by fence pointer instead.
 *
 * result is 0 for jobs that amdgpu skipped because a reset lost VRAM: it only
 * marks the fence, with -ECANCELED, so look there too.
 */
static int fin_pre(struct kprobe *p, struct pt_regs *regs)
{
	struct drm_sched_fence *fence =
		(void *)regs_get_kernel_argument(regs, 0);
	int result = (int)regs_get_kernel_argument(regs, 1);

	if (nl_forget(NL_JOB, NULL, (u64)(uintptr_t)fence, NL_ANY_TIME))
		atomic64_inc(result || fence->finished.error ?
			     &nl_jobs_err : &nl_jobs_done);
	return 0;
}

/*
 * Backstop for jobs fin_pre never sees. Every armed job ends here, and two
 * kinds get this far while still recorded:
 *   late    - finished, but the kprobe was skipped because its interrupt
 *             landed on top of another probe handler (see nmissed);
 *   aborted - amdgpu_cs_submit() armed it, then bailed out (-EAGAIN when a
 *             userptr was invalidated), so it never ran at all.
 */
static int cleanup_pre(struct kprobe *p, struct pt_regs *regs)
{
	struct drm_sched_job *job = (void *)regs_get_kernel_argument(regs, 0);
	struct drm_sched_fence *fence = job->s_fence;

	if (!fence)
		return 0;
	if (!nl_forget(NL_JOB, NULL, (u64)(uintptr_t)fence, NL_ANY_TIME))
		return 0;
	if (test_bit(DMA_FENCE_FLAG_SIGNALED_BIT, &fence->finished.flags))
		atomic64_inc(&nl_jobs_late);
	else
		atomic64_inc(&nl_jobs_aborted);
	return 0;
}

/* ---------- teardown and reset ---------- */

/*
 * drm_gem_release(dev, drm_file), then amdgpu_driver_postclose_kms(dev,
 * drm_file): the last close of a render node. The kernel frees every object of
 * that file without any ioctl. The first hook is in DRM core, so it still
 * works if amdgpu was loaded after us.
 */
static int drm_release_pre(struct kprobe *p, struct pt_regs *regs)
{
	if (nl_is_amdgpu((void *)regs_get_kernel_argument(regs, 0)))
		nl_forget_owner((void *)regs_get_kernel_argument(regs, 1));
	return 0;
}

/*
 * KFD state belongs to the process, not to the /dev/kfd file: opening it twice
 * gives the same kfd_process, and closing it frees nothing. It goes away with
 * the address space, kfd_process_notifier_release(mn, mm).
 */
static int kfd_mm_release_pre(struct kprobe *p, struct pt_regs *regs)
{
	nl_forget_mm((void *)regs_get_kernel_argument(regs, 1));
	return 0;
}

/*
 * kfd_process_notifier_release_internal(process): also runs when a secondary
 * process (7.0) is closed. The compiler may inline other calls to it, so this
 * complements kfd_mm_release_pre() and does not replace it.
 */
static int kfd_process_release_pre(struct kprobe *p, struct pt_regs *regs)
{
	nl_forget_owner((void *)regs_get_kernel_argument(regs, 0));
	return 0;
}

/* Record how much state was live when the driver reported a reset. */
static void nl_note_reset(const char *source)
{
	struct nl_reset *r;
	unsigned long flags;
	int i;

	spin_lock_irqsave(&nl_lock, flags);
	r = &nl_resets[nl_nresets++ % NL_MAX_RESETS];
	r->t_ns = ktime_get_ns();
	r->source = source;
	r->tgid = current->tgid;
	strscpy(r->comm, current->comm, sizeof(r->comm));
	for (i = 0; i < NL_NKINDS; i++)
		r->live[i] = atomic_read(&nl_live[i]);
	spin_unlock_irqrestore(&nl_lock, flags);
}

/* Start of a full device reset. */
static int reset_pre(struct kprobe *p, struct pt_regs *regs)
{
	nl_note_reset("device");
	return 0;
}

/*
 * drm_dev_wedged_event(dev, ...), newer kernels only: a reset finished. It is
 * the only sign of a single-ring reset. A full reset shows up twice, as
 * "device" and then "done".
 */
static int wedged_pre(struct kprobe *p, struct pt_regs *regs)
{
	if (nl_is_amdgpu((void *)regs_get_kernel_argument(regs, 0)))
		nl_note_reset("done");
	return 0;
}

static struct kprobe nl_kprobes[] = {
	{ .symbol_name = "drm_sched_fence_finished", .pre_handler = fin_pre },
	{ .symbol_name = "drm_sched_job_cleanup", .pre_handler = cleanup_pre },
	{ .symbol_name = "drm_gem_release", .pre_handler = drm_release_pre },
	{ .symbol_name = "amdgpu_driver_postclose_kms",
	  .pre_handler = drm_release_pre },
	{ .symbol_name = "kfd_process_notifier_release",
	  .pre_handler = kfd_mm_release_pre },
	{ .symbol_name = "kfd_process_notifier_release_internal",
	  .pre_handler = kfd_process_release_pre },
	{ .symbol_name = "amdgpu_device_gpu_recover",
	  .pre_handler = reset_pre },
	{ .symbol_name = "drm_dev_wedged_event", .pre_handler = wedged_pre },
};
static bool nl_kp_ok[ARRAY_SIZE(nl_kprobes)];
static bool arm_ok;

/* ---------- debugfs ---------- */

struct nl_sum {
	pid_t tgid;
	char comm[TASK_COMM_LEN];
	u64 n[NL_NKINDS];
	u64 vram, gtt;
};

/* KFD allocates half of what it is asked for AQL queue rings. */
static u64 nl_kfd_bytes(const struct nl_obj *o)
{
	if (o->b & KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM)
		return PAGE_ALIGN(o->a >> 1);
	return o->a;
}

static void nl_sum_add(struct nl_sum *s, const struct nl_obj *o)
{
	s->n[o->kind]++;
	if (o->kind == NL_BUF_DRM) {
		if (o->b & AMDGPU_GEM_DOMAIN_VRAM)
			s->vram += o->a;
		else if (o->b & AMDGPU_GEM_DOMAIN_GTT)
			s->gtt += o->a;
	} else if (o->kind == NL_BUF_KFD) {
		if (o->b & KFD_IOC_ALLOC_MEM_FLAGS_VRAM)
			s->vram += nl_kfd_bytes(o);
		else if (o->b & KFD_IOC_ALLOC_MEM_FLAGS_GTT)
			s->gtt += nl_kfd_bytes(o);
	}
}

static int summary_show(struct seq_file *m, void *v)
{
	struct nl_sum *sum;
	struct nl_obj *o;
	unsigned long flags;
	int bkt, i, n = 0;
	u64 skipped = 0;

	sum = kcalloc(NL_MAX_PROCS, sizeof(*sum), GFP_KERNEL);
	if (!sum)
		return -ENOMEM;

	/* One bucket per lock hold: interrupts stay off only briefly. */
	for (bkt = 0; bkt < HASH_SIZE(nl_table); bkt++) {
		spin_lock_irqsave(&nl_lock, flags);
		hlist_for_each_entry(o, &nl_table[bkt], node) {
			for (i = 0; i < n && sum[i].tgid != o->tgid; i++)
				;
			if (i == NL_MAX_PROCS) {
				skipped++;
				continue;
			}
			if (i == n) {
				sum[n].tgid = o->tgid;
				strscpy(sum[n].comm, o->comm, TASK_COMM_LEN);
				n++;
			}
			nl_sum_add(&sum[i], o);
		}
		spin_unlock_irqrestore(&nl_lock, flags);
	}

	seq_printf(m, "%-7s %8s %8s", "tgid", "vram_MiB", "gtt_MiB");
	for (i = 0; i < NL_NKINDS; i++)
		seq_printf(m, " %7s", nl_kind_name[i]);
	seq_puts(m, "  comm\n");
	for (bkt = 0; bkt < n; bkt++) {
		seq_printf(m, "%-7d %8llu %8llu", sum[bkt].tgid,
			   sum[bkt].vram >> 20, sum[bkt].gtt >> 20);
		for (i = 0; i < NL_NKINDS; i++)
			seq_printf(m, " %7llu", sum[bkt].n[i]);
		seq_puts(m, "  ");
		seq_escape(m, sum[bkt].comm, "\t\n\\");
		seq_putc(m, '\n');
	}
	if (skipped)
		seq_printf(m, "# %llu objects of further processes not shown\n",
			   skipped);
	kfree(sum);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(summary);

/* "objects" walks one hash bucket per step; position 0 is the header. */
static void *objects_start(struct seq_file *m, loff_t *pos)
{
	if (*pos == 0)
		return SEQ_START_TOKEN;
	return *pos <= HASH_SIZE(nl_table) ? pos : NULL;
}

static void *objects_next(struct seq_file *m, void *v, loff_t *pos)
{
	++*pos;
	return *pos <= HASH_SIZE(nl_table) ? pos : NULL;
}

static void objects_stop(struct seq_file *m, void *v)
{
}

static int objects_show(struct seq_file *m, void *v)
{
	struct nl_obj *o;
	unsigned long flags;
	u64 now;

	if (v == SEQ_START_TOKEN) {
		seq_puts(m, "kind\ttgid\tkey\ta\tb\tc\td\tage_ms\towner\tring\tcomm\tgeneration\n");
		return 0;
	}

	spin_lock_irqsave(&nl_lock, flags);
	now = ktime_get_ns();
	hlist_for_each_entry(o, &nl_table[*(loff_t *)v - 1], node) {
		/* Fence pointers are internal lookup keys, never snapshot IDs. */
		u64 key = o->kind == NL_JOB ? o->generation : o->key;

		seq_printf(m, "%s\t%d\t0x%llx\t0x%llx\t0x%llx\t0x%llx\t0x%llx\t%llu\t",
			   nl_kind_name[o->kind], o->tgid, key,
			   o->a, o->b, o->c, o->d,
			   (now - o->t_ns) / NSEC_PER_MSEC);
		if (o->owner)
			seq_printf(m, "%p\t", o->owner);	/* hashed id */
		else
			seq_puts(m, "-\t");
		seq_escape(m, o->ring[0] ? o->ring : "-", "\t\n\r\\");
		seq_putc(m, '\t');
		seq_escape(m, o->comm, "\t\n\r\\");
		seq_printf(m, "\t%llu\n", o->generation);
	}
	spin_unlock_irqrestore(&nl_lock, flags);
	return 0;
}

static const struct seq_operations objects_sops = {
	.start = objects_start,
	.next = objects_next,
	.stop = objects_stop,
	.show = objects_show,
};
DEFINE_SEQ_ATTRIBUTE(objects);

static int resets_show(struct seq_file *m, void *v)
{
	struct nl_reset *copy;
	unsigned long flags;
	u64 total, seq;
	int i;

	copy = kmalloc(sizeof(nl_resets), GFP_KERNEL);
	if (!copy)
		return -ENOMEM;
	spin_lock_irqsave(&nl_lock, flags);
	memcpy(copy, nl_resets, sizeof(nl_resets));
	total = nl_nresets;
	spin_unlock_irqrestore(&nl_lock, flags);

	seq_puts(m, "seq\tt_ns\tsource\ttgid");
	for (i = 0; i < NL_NKINDS; i++)
		seq_printf(m, "\t%s", nl_kind_name[i]);
	seq_puts(m, "\tcomm\n");
	seq = total > NL_MAX_RESETS ? total - NL_MAX_RESETS : 0;
	for (; seq < total; seq++) {
		struct nl_reset *r = &copy[seq % NL_MAX_RESETS];

		seq_printf(m, "%llu\t%llu\t%s\t%d", seq, r->t_ns,
			   r->source, r->tgid);
		for (i = 0; i < NL_NKINDS; i++)
			seq_printf(m, "\t%d", r->live[i]);
		seq_putc(m, '\t');
		seq_escape(m, r->comm, "\t\n\\");
		seq_putc(m, '\n');
	}
	kfree(copy);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(resets);

/* GONE: the probed module was unloaded, and the probe died with it. */
static const char *nl_hook_state(bool registered, struct kprobe *kp)
{
	if (!registered)
		return "NO";
	return kprobe_gone(kp) ? "GONE" : "yes";
}

static int stats_show(struct seq_file *m, void *v)
{
	int i;

	seq_printf(m, "%-33s %-10s %-10s %s\n",
		   "hook", "registered", "hits", "nmissed");
	for (i = 0; i < ARRAY_SIZE(nl_hooks); i++)
		seq_printf(m, "%-33s %-10s %-10lld %lu\n", nl_hooks[i].symbol,
			   nl_hook_state(nl_hooks[i].registered,
					 &nl_hooks[i].rp.kp),
			   (s64)atomic64_read(&nl_hooks[i].hits),
			   nl_hooks[i].rp.nmissed + nl_hooks[i].rp.kp.nmissed);
	seq_printf(m, "%-33s %-10s %-10lld %lu\n", arm_rp.kp.symbol_name,
		   nl_hook_state(arm_ok, &arm_rp.kp),
		   (s64)atomic64_read(&arm_hits),
		   arm_rp.nmissed + arm_rp.kp.nmissed);
	for (i = 0; i < ARRAY_SIZE(nl_kprobes); i++)
		seq_printf(m, "%-33s %-10s %-10s %lu\n",
			   nl_kprobes[i].symbol_name,
			   nl_hook_state(nl_kp_ok[i], &nl_kprobes[i]), "-",
			   nl_kprobes[i].nmissed);
	seq_printf(m, "objects=%d dropped=%lld replaced=%lld unknown_frees=%lld\n",
		   atomic_read(&nl_nobjs), (s64)atomic64_read(&nl_dropped),
		   (s64)atomic64_read(&nl_replaced),
		   (s64)atomic64_read(&nl_unknown));
	seq_printf(m, "jobs_done=%lld jobs_err=%lld jobs_late=%lld jobs_aborted=%lld\n",
		   (s64)atomic64_read(&nl_jobs_done),
		   (s64)atomic64_read(&nl_jobs_err),
		   (s64)atomic64_read(&nl_jobs_late),
		   (s64)atomic64_read(&nl_jobs_aborted));
	seq_printf(m, "instance_ns=%llu sampled_ns=%llu\n",
		   nl_instance_ns, ktime_get_ns());
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(stats);

/* ---------- load / unload ---------- */

static struct dentry *nl_dir;

/* Unregistering waits until no handler is still running. */
static void nl_unhook_all(void)
{
	int i;

	for (i = 0; i < ARRAY_SIZE(nl_hooks); i++)
		if (nl_hooks[i].registered)
			unregister_kretprobe(&nl_hooks[i].rp);
	if (arm_ok)
		unregister_kretprobe(&arm_rp);
	for (i = 0; i < ARRAY_SIZE(nl_kprobes); i++)
		if (nl_kp_ok[i])
			unregister_kprobe(&nl_kprobes[i]);
}

static void nl_free_all(void)
{
	struct nl_obj *o;
	struct hlist_node *tmp;
	int bkt;

	hash_for_each_safe(nl_table, bkt, tmp, o, node) {
		hash_del(&o->node);
		kfree(o);
	}
}

static int __init nl_init(void)
{
	int total = ARRAY_SIZE(nl_hooks) + 1 + ARRAY_SIZE(nl_kprobes);
	int i, r, ok = 0;

	nl_instance_ns = ktime_get_ns();
	/* Removal hooks first, so nothing is recorded that we can't retire. */
	for (i = 0; i < ARRAY_SIZE(nl_kprobes); i++) {
		r = register_kprobe(&nl_kprobes[i]);
		nl_kp_ok[i] = r == 0;
		if (r)
			pr_warn("nooks_ledger: %s not hooked (%d)\n",
				nl_kprobes[i].symbol_name, r);
		else
			ok++;
	}
	for (i = 0; i < ARRAY_SIZE(nl_hooks); i++) {
		struct nl_hook *h = &nl_hooks[i];

		h->rp.kp.symbol_name = h->symbol;
		h->rp.entry_handler = nl_entry;
		h->rp.handler = nl_return;
		h->rp.data_size = sizeof(struct nl_call);
		h->rp.maxactive = 64;	/* ioctls can sleep while "active" */
		r = register_kretprobe(&h->rp);
		h->registered = r == 0;
		if (r)
			pr_warn("nooks_ledger: %s not hooked (%d)\n",
				h->symbol, r);
		else
			ok++;
	}
	r = register_kretprobe(&arm_rp);
	arm_ok = r == 0;
	if (r)
		pr_warn("nooks_ledger: %s not hooked (%d)\n",
			arm_rp.kp.symbol_name, r);
	else
		ok++;

	if (!ok) {
		pr_err("nooks_ledger: nothing hooked; is amdgpu loaded?\n");
		return -ENOENT;
	}

	nl_dir = debugfs_create_dir("nooks_ledger", NULL);
	debugfs_create_file("summary", 0400, nl_dir, NULL, &summary_fops);
	debugfs_create_file("objects", 0400, nl_dir, NULL, &objects_fops);
	debugfs_create_file("resets", 0400, nl_dir, NULL, &resets_fops);
	debugfs_create_file("stats", 0400, nl_dir, NULL, &stats_fops);
	pr_info("nooks_ledger: loaded, %d/%d hooks\n", ok, total);
	return 0;
}

static void __exit nl_exit(void)
{
	debugfs_remove_recursive(nl_dir);
	nl_unhook_all();
	nl_free_all();
	pr_info("nooks_ledger: unloaded\n");
}

module_init(nl_init);
module_exit(nl_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Per-handle ledger of amdgpu state (Nooks-GPU)");
