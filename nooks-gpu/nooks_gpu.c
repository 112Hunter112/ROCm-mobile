// SPDX-License-Identifier: GPL-2.0
/*
 * nooks_gpu — per-process GPU driver state tracker.
 *
 * Phase 1 of the Nooks-GPU project: a passive-mode observation layer in the
 * spirit of Shadow Drivers (OSDI '04), reconstructed from outside the driver
 * using kprobes so it loads on a stock kernel with no driver patches.
 *
 * The driver-specific knowledge lives entirely in per-driver PROBE PROFILES
 * (see ng_profiles[]): a table of symbols to probe and the semantic event
 * each maps to. Select one at load time with profile=amdgpu|i915|xe|generic.
 * DRM-core symbols (GEM close, GEM mmap) are probed for every profile.
 *
 * All probe symbols were verified against kernel source (drivers/gpu/drm/);
 * a symbol that still fails to resolve on the running kernel (version skew,
 * driver not loaded, config differences) is skipped rather than failing the
 * load — /sys/kernel/debug/nooks_gpu/probes reports what actually attached.
 */

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/kprobes.h>
#include <linux/hashtable.h>
#include <linux/spinlock.h>
#include <linux/debugfs.h>
#include <linux/seq_file.h>
#include <linux/sched.h>
#include <linux/sched/signal.h>
#include <linux/pid.h>
#include <linux/jiffies.h>
#include <linux/slab.h>
#include <linux/rcupdate.h>
#include <linux/string.h>

#define NG_HASH_BITS	8
#define NG_MAX_RESETS	32
#define NG_MAX_PROCS	4096

enum ng_event {
	NG_EV_IOCTL = 0,	/* any ioctl on the tracked driver	*/
	NG_EV_GEM_CREATE,	/* buffer object creation entered	*/
	NG_EV_GEM_CREATE_OK,	/* ...returned success			*/
	NG_EV_GEM_CREATE_FAIL,	/* ...returned error			*/
	NG_EV_GEM_CLOSE,	/* GEM handle close (DRM core)		*/
	NG_EV_GEM_VA,		/* GPU VM map/unmap (vm_bind-style)	*/
	NG_EV_CS_SUBMIT,	/* command submission entered		*/
	NG_EV_CS_FAIL,		/* ...returned error			*/
	NG_EV_CTX,		/* context / GPU-VM lifecycle ioctl	*/
	NG_EV_MMAP,		/* CPU mapping of GPU memory		*/
	NG_EV_KFD_IOCTL,	/* ROCm/KFD compute path (AMD only)	*/
	NG_EV_COUNT,
};

static const char *const ng_event_names[NG_EV_COUNT] = {
	"ioctl", "gem_create", "create_ok", "create_err", "gem_close",
	"gem_va", "cs_submit", "cs_err", "ctx", "mmap", "kfd",
};

struct ng_proc {
	struct hlist_node node;
	pid_t tgid;
	u64 started_ns;
	char comm[TASK_COMM_LEN];
	u64 counts[NG_EV_COUNT];
	unsigned long first_seen;	/* jiffies */
	unsigned long last_seen;	/* jiffies */
};

struct ng_reset_event {
	unsigned long when;		/* jiffies */
	pid_t tgid;			/* current at reset entry, if any */
	char comm[TASK_COMM_LEN];
};

static DEFINE_HASHTABLE(ng_procs, NG_HASH_BITS);
static DEFINE_SPINLOCK(ng_lock);
static u64 ng_total_events;
static u64 ng_dropped, ng_reused;
static unsigned int ng_proc_count;
static unsigned int max_processes = NG_MAX_PROCS;
module_param(max_processes, uint, 0444);
MODULE_PARM_DESC(max_processes, "maximum process rows retained per load (1-4096)");

static struct ng_reset_event ng_resets[NG_MAX_RESETS];
static unsigned int ng_reset_head;	/* next slot */
static u64 ng_reset_total;

static struct dentry *ng_debugfs_dir;

static char *profile = "amdgpu";
module_param(profile, charp, 0444);
MODULE_PARM_DESC(profile,
	"probe profile: amdgpu (default), i915, xe, or generic (DRM core only, any driver)");

/*
 * One probe per tracked symbol. The pre-handler bumps the per-process
 * counter identified by 'event'; handlers run with preemption disabled so
 * everything below is spinlock + GFP_ATOMIC only.
 */
struct ng_probe {
	struct kprobe kp;
	enum ng_event event;
	bool attached;
};

/*
 * Return-value pairing: a kretprobe per call we want success/failure
 * accounting for. The shadow-driver "tape" needs to know which creations
 * actually materialized state, not just that the ioctl was entered.
 * ev_ok == NG_EV_COUNT means "don't count the success case".
 */
struct ng_ret_probe {
	struct kretprobe rp;
	enum ng_event ev_ok;
	enum ng_event ev_fail;
	bool attached;
};

static struct ng_proc *ng_proc_lookup(pid_t tgid)
{
	struct ng_proc *p;

	hash_for_each_possible(ng_procs, p, node, tgid)
		if (p->tgid == tgid)
			return p;
	return NULL;
}

static void ng_account(enum ng_event ev)
{
	struct ng_proc *p;
	unsigned long flags;
	pid_t tgid = task_tgid_nr(current);
	u64 started = current->group_leader->start_boottime;

	spin_lock_irqsave(&ng_lock, flags);
	p = ng_proc_lookup(tgid);
	if (!p) {
		if (ng_proc_count >= max_processes)
			goto dropped;
		p = kzalloc(sizeof(*p), GFP_ATOMIC);
		if (!p)
			goto dropped;
		p->tgid = tgid;
		hash_add(ng_procs, &p->node, tgid);
		ng_proc_count++;
	} else if (p->started_ns != started) {
		/* A recycled number must not inherit the previous client's work. */
		memset(p->counts, 0, sizeof(p->counts));
		ng_reused++;
	} else {
		goto account;
	}
	p->started_ns = started;
	get_task_comm(p->comm, current->group_leader);
	p->first_seen = jiffies;
account:
	p->counts[ev]++;
	p->last_seen = jiffies;
	ng_total_events++;
	spin_unlock_irqrestore(&ng_lock, flags);
	return;
dropped:
	ng_dropped++;
	spin_unlock_irqrestore(&ng_lock, flags);
}

static int ng_pre_handler(struct kprobe *kp, struct pt_regs *regs)
{
	struct ng_probe *np = container_of(kp, struct ng_probe, kp);

	ng_account(np->event);
	return 0;
}

static int ng_ret_handler(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct ng_ret_probe *nrp =
		container_of(get_kretprobe(ri), struct ng_ret_probe, rp);
	long ret = regs_return_value(regs);
	enum ng_event ev = ret == 0 ? nrp->ev_ok : nrp->ev_fail;

	if (ev != NG_EV_COUNT)
		ng_account(ev);
	return 0;
}

static int ng_reset_handler(struct kprobe *kp, struct pt_regs *regs)
{
	unsigned long flags;
	struct ng_reset_event *ev;
	u64 total;

	spin_lock_irqsave(&ng_lock, flags);
	ev = &ng_resets[ng_reset_head];
	ng_reset_head = (ng_reset_head + 1) % NG_MAX_RESETS;
	total = ++ng_reset_total;
	ev->when = jiffies;
	if (current && !(current->flags & PF_KTHREAD)) {
		ev->tgid = task_tgid_nr(current);
		get_task_comm(ev->comm, current);
	} else {
		ev->tgid = 0;
		strscpy(ev->comm, "[kernel]", sizeof(ev->comm));
	}
	spin_unlock_irqrestore(&ng_lock, flags);

	pr_warn_ratelimited("nooks_gpu: GPU reset entered (total %llu)\n", total);
	return 0;
}

/* ---------------- probe profiles ---------------- */

#define NG_PROBE(sym, ev)						\
	{ .kp = { .symbol_name = sym, .pre_handler = ng_pre_handler },	\
	  .event = ev }

#define NG_RET_PROBE(sym, ok, fail)					\
	{ .rp = { .kp.symbol_name = sym, .handler = ng_ret_handler,	\
		  .maxactive = 64 },					\
	  .ev_ok = ok, .ev_fail = fail }

/* DRM core: dispatched for every driver, probed under every profile. */
static struct ng_probe ng_common_probes[] = {
	NG_PROBE("drm_gem_close_ioctl",		NG_EV_GEM_CLOSE),
	NG_PROBE("drm_gem_mmap",		NG_EV_MMAP),
};

static struct ng_probe ng_amdgpu_probes[] = {
	NG_PROBE("amdgpu_drm_ioctl",		NG_EV_IOCTL),
	NG_PROBE("amdgpu_gem_create_ioctl",	NG_EV_GEM_CREATE),
	NG_PROBE("amdgpu_gem_va_ioctl",		NG_EV_GEM_VA),
	NG_PROBE("amdgpu_cs_ioctl",		NG_EV_CS_SUBMIT),
	NG_PROBE("amdgpu_ctx_ioctl",		NG_EV_CTX),
	NG_PROBE("kfd_ioctl",			NG_EV_KFD_IOCTL),
};

static struct ng_ret_probe ng_amdgpu_ret_probes[] = {
	NG_RET_PROBE("amdgpu_gem_create_ioctl",
		     NG_EV_GEM_CREATE_OK, NG_EV_GEM_CREATE_FAIL),
	/* successful submits are cs_submit - cs_err; only count failures */
	NG_RET_PROBE("amdgpu_cs_ioctl", NG_EV_COUNT, NG_EV_CS_FAIL),
};

/* i915 has no ioctl wrapper of its own; drm_ioctl is the entry point. */
static struct ng_probe ng_i915_probes[] = {
	NG_PROBE("drm_ioctl",			NG_EV_IOCTL),
	NG_PROBE("i915_gem_create_ioctl",	NG_EV_GEM_CREATE),
	NG_PROBE("i915_gem_execbuffer2_ioctl",	NG_EV_CS_SUBMIT),
	NG_PROBE("i915_gem_context_create_ioctl", NG_EV_CTX),
};

static struct ng_ret_probe ng_i915_ret_probes[] = {
	NG_RET_PROBE("i915_gem_create_ioctl",
		     NG_EV_GEM_CREATE_OK, NG_EV_GEM_CREATE_FAIL),
	NG_RET_PROBE("i915_gem_execbuffer2_ioctl", NG_EV_COUNT, NG_EV_CS_FAIL),
};

/* xe_vm_create is address-space creation — the closest analog to a ctx. */
static struct ng_probe ng_xe_probes[] = {
	NG_PROBE("drm_ioctl",			NG_EV_IOCTL),
	NG_PROBE("xe_gem_create_ioctl",		NG_EV_GEM_CREATE),
	NG_PROBE("xe_vm_bind_ioctl",		NG_EV_GEM_VA),
	NG_PROBE("xe_exec_ioctl",		NG_EV_CS_SUBMIT),
	NG_PROBE("xe_vm_create_ioctl",		NG_EV_CTX),
};

static struct ng_ret_probe ng_xe_ret_probes[] = {
	NG_RET_PROBE("xe_gem_create_ioctl",
		     NG_EV_GEM_CREATE_OK, NG_EV_GEM_CREATE_FAIL),
	NG_RET_PROBE("xe_exec_ioctl", NG_EV_COUNT, NG_EV_CS_FAIL),
};

/* generic: DRM core only; works against any driver (virtio-gpu, etc.). */
static struct ng_probe ng_generic_probes[] = {
	NG_PROBE("drm_ioctl",			NG_EV_IOCTL),
};

struct ng_profile {
	const char *name;
	struct ng_probe *probes;
	size_t nprobes;
	struct ng_ret_probe *ret_probes;
	size_t nret;
	const char *reset_symbol;	/* NULL = no reset probe */
};

/*
 * Adding a new driver == adding a profile row here (plus its tables above).
 * Notably absent: Apple Silicon (asahi). Three blockers, revisit when they
 * move: (1) Asahi Linux has no GPU driver for M3-generation hardware;
 * (2) the asahi DRM driver is Rust, so its kallsyms entries are mangled —
 * a profile would need runtime symbol resolution by substring match rather
 * than exact names; (3) no ROCm/CUDA-class compute stack exists there, so
 * workload parity with the other profiles is limited to graphics.
 */
static const struct ng_profile ng_profiles[] = {
	{ "amdgpu",
	  ng_amdgpu_probes, ARRAY_SIZE(ng_amdgpu_probes),
	  ng_amdgpu_ret_probes, ARRAY_SIZE(ng_amdgpu_ret_probes),
	  "amdgpu_device_gpu_recover" },
	{ "i915",
	  ng_i915_probes, ARRAY_SIZE(ng_i915_probes),
	  ng_i915_ret_probes, ARRAY_SIZE(ng_i915_ret_probes),
	  "intel_gt_reset" },
	{ "xe",
	  ng_xe_probes, ARRAY_SIZE(ng_xe_probes),
	  ng_xe_ret_probes, ARRAY_SIZE(ng_xe_ret_probes),
	  "xe_gt_reset_async" },
	{ "generic",
	  ng_generic_probes, ARRAY_SIZE(ng_generic_probes),
	  NULL, 0, NULL },
};

static const struct ng_profile *ng_active;

static struct ng_probe ng_reset_probe = {
	.kp = { .pre_handler = ng_reset_handler },
};

/* ---------------- debugfs ---------------- */

static bool ng_task_alive(const struct ng_proc *p)
{
	struct task_struct *task;
	bool alive;

	rcu_read_lock();
	task = pid_task(find_pid_ns(p->tgid, &init_pid_ns), PIDTYPE_TGID);
	alive = task && task->start_boottime == p->started_ns;
	rcu_read_unlock();
	return alive;
}

static int ng_processes_show(struct seq_file *m, void *v)
{
	struct ng_proc *p;
	unsigned long flags;
	int bkt, i;

	seq_printf(m, "%-8s %-16s %-6s %-10s %-9s", "tgid", "comm", "alive",
		   "idle_ms", "live_bo");
	for (i = 0; i < NG_EV_COUNT; i++)
		seq_printf(m, " %-10s", ng_event_names[i]);
	seq_putc(m, '\n');

	spin_lock_irqsave(&ng_lock, flags);
	hash_for_each(ng_procs, bkt, p, node) {
		/* estimate; can drift on multi-DRM-driver systems */
		s64 live_bo = (s64)p->counts[NG_EV_GEM_CREATE_OK] -
			      (s64)p->counts[NG_EV_GEM_CLOSE];

		seq_printf(m, "%-8d ", p->tgid);
		seq_escape(m, p->comm, " \t\n\r\\");
		seq_printf(m, " %-6s %-10u %-9lld",
			   ng_task_alive(p) ? "yes" : "no",
			   jiffies_to_msecs(jiffies - p->last_seen), live_bo);
		for (i = 0; i < NG_EV_COUNT; i++)
			seq_printf(m, " %-10llu", p->counts[i]);
		seq_putc(m, '\n');
	}
	spin_unlock_irqrestore(&ng_lock, flags);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(ng_processes);

static int ng_probes_show(struct seq_file *m, void *v)
{
	int i;

	seq_printf(m, "profile: %s\n", ng_active->name);
	for (i = 0; i < ARRAY_SIZE(ng_common_probes); i++)
		seq_printf(m, "%-28s %s\n",
			   ng_common_probes[i].kp.symbol_name,
			   ng_common_probes[i].attached ? "attached" : "missing");
	for (i = 0; i < ng_active->nprobes; i++)
		seq_printf(m, "%-28s %s\n",
			   ng_active->probes[i].kp.symbol_name,
			   ng_active->probes[i].attached ? "attached" : "missing");
	for (i = 0; i < ng_active->nret; i++)
		seq_printf(m, "%-28s %s (ret)\n",
			   ng_active->ret_probes[i].rp.kp.symbol_name,
			   ng_active->ret_probes[i].attached ? "attached" : "missing");
	if (ng_active->reset_symbol)
		seq_printf(m, "%-28s %s (reset)\n", ng_active->reset_symbol,
			   ng_reset_probe.attached ? "attached" : "missing");
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(ng_probes);

static int ng_resets_show(struct seq_file *m, void *v)
{
	unsigned long flags;
	unsigned int i, idx;

	spin_lock_irqsave(&ng_lock, flags);
	seq_printf(m, "total_resets: %llu\n", ng_reset_total);
	for (i = 0; i < NG_MAX_RESETS; i++) {
		idx = (ng_reset_head + i) % NG_MAX_RESETS;
		if (!ng_resets[idx].when)
			continue;
		seq_printf(m, "age_ms=%-10u tgid=%-8d comm=",
			   jiffies_to_msecs(jiffies - ng_resets[idx].when),
			   ng_resets[idx].tgid);
		seq_escape(m, ng_resets[idx].comm, " \t\n\r\\");
		seq_putc(m, '\n');
	}
	spin_unlock_irqrestore(&ng_lock, flags);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(ng_resets);

static int ng_stats_show(struct seq_file *m, void *v)
{
	unsigned long flags;

	spin_lock_irqsave(&ng_lock, flags);
	seq_printf(m, "profile: %s\n", ng_active->name);
	seq_printf(m, "processes_tracked: %u\n", ng_proc_count);
	seq_printf(m, "dropped_events: %llu\n", ng_dropped);
	seq_printf(m, "reused_pids: %llu\n", ng_reused);
	seq_printf(m, "total_events: %llu\n", ng_total_events);
	seq_printf(m, "total_resets: %llu\n", ng_reset_total);
	spin_unlock_irqrestore(&ng_lock, flags);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(ng_stats);

/* ---------------- module lifecycle ---------------- */

static int ng_register_probe_set(struct ng_probe *probes, size_t n)
{
	int i, ret, attached = 0;

	for (i = 0; i < n; i++) {
		ret = register_kprobe(&probes[i].kp);
		if (ret) {
			pr_info("nooks_gpu: probe %s unavailable (%d)\n",
				probes[i].kp.symbol_name, ret);
			continue;
		}
		probes[i].attached = true;
		attached++;
	}
	return attached;
}

static void ng_unregister_probes(void)
{
	int i;

	for (i = 0; i < ARRAY_SIZE(ng_common_probes); i++)
		if (ng_common_probes[i].attached)
			unregister_kprobe(&ng_common_probes[i].kp);
	for (i = 0; i < ng_active->nprobes; i++)
		if (ng_active->probes[i].attached)
			unregister_kprobe(&ng_active->probes[i].kp);
	for (i = 0; i < ng_active->nret; i++)
		if (ng_active->ret_probes[i].attached)
			unregister_kretprobe(&ng_active->ret_probes[i].rp);
	if (ng_reset_probe.attached)
		unregister_kprobe(&ng_reset_probe.kp);
}

static void ng_free_table(void)
{
	struct ng_proc *p;
	struct hlist_node *tmp;
	int bkt;

	hash_for_each_safe(ng_procs, bkt, tmp, p, node) {
		hash_del(&p->node);
		kfree(p);
	}
}

static int __init ng_init(void)
{
	int i, ret, attached = 0;

	if (!max_processes || max_processes > NG_MAX_PROCS)
		return -EINVAL;
	for (i = 0; i < ARRAY_SIZE(ng_profiles); i++)
		if (!strcmp(profile, ng_profiles[i].name))
			ng_active = &ng_profiles[i];
	if (!ng_active) {
		pr_err("nooks_gpu: unknown profile '%s' (amdgpu|i915|xe|generic)\n",
		       profile);
		return -EINVAL;
	}

	attached += ng_register_probe_set(ng_common_probes,
					  ARRAY_SIZE(ng_common_probes));
	attached += ng_register_probe_set(ng_active->probes,
					  ng_active->nprobes);

	for (i = 0; i < ng_active->nret; i++) {
		ret = register_kretprobe(&ng_active->ret_probes[i].rp);
		if (ret) {
			pr_info("nooks_gpu: ret probe %s unavailable (%d)\n",
				ng_active->ret_probes[i].rp.kp.symbol_name,
				ret);
			continue;
		}
		ng_active->ret_probes[i].attached = true;
		attached++;
	}

	if (ng_active->reset_symbol) {
		ng_reset_probe.kp.symbol_name = ng_active->reset_symbol;
		ret = register_kprobe(&ng_reset_probe.kp);
		if (!ret) {
			ng_reset_probe.attached = true;
			attached++;
		} else {
			pr_info("nooks_gpu: reset probe unavailable (%d)\n",
				ret);
		}
	}

	if (!attached) {
		pr_err("nooks_gpu: no probes attached — is the %s driver loaded? (profile=generic works with any DRM driver)\n",
		       ng_active->name);
		return -ENODEV;
	}

	ng_debugfs_dir = debugfs_create_dir("nooks_gpu", NULL);
	debugfs_create_file("processes", 0400, ng_debugfs_dir, NULL,
			    &ng_processes_fops);
	debugfs_create_file("probes", 0444, ng_debugfs_dir, NULL,
			    &ng_probes_fops);
	debugfs_create_file("resets", 0400, ng_debugfs_dir, NULL,
			    &ng_resets_fops);
	debugfs_create_file("stats", 0444, ng_debugfs_dir, NULL,
			    &ng_stats_fops);

	pr_info("nooks_gpu: loaded, profile=%s, %d probes attached\n",
		ng_active->name, attached);
	return 0;
}

static void __exit ng_exit(void)
{
	ng_unregister_probes();
	debugfs_remove_recursive(ng_debugfs_dir);
	ng_free_table();
	pr_info("nooks_gpu: unloaded\n");
}

module_init(ng_init);
module_exit(ng_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Parth Aditya <paditya2@wisc.edu>");
MODULE_DESCRIPTION("Per-process GPU driver state tracker (Nooks-GPU phase 1)");
