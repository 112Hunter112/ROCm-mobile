// SPDX-License-Identifier: GPL-2.0
/*
 * nooks_gpu — per-process GPU driver state tracker for amdgpu.
 *
 * Phase 1 of the Nooks-GPU project: a passive-mode observation layer in the
 * spirit of Shadow Drivers (OSDI '04), reconstructed from outside the driver
 * using kprobes so it loads on a stock kernel with no amdgpu patches.
 *
 * Attaches kprobes to the amdgpu ioctl surface (GEM create, VA map, command
 * submission, context lifecycle, mmap), the KFD/ROCm compute ioctl path, and
 * the GPU reset entry point. Maintains a tgid-keyed table of per-process
 * counters and exposes it via /sys/kernel/debug/nooks_gpu/.
 *
 * Probes that do not resolve on the running kernel (symbol renamed, driver
 * not loaded, config differences) are skipped rather than failing the load;
 * /sys/kernel/debug/nooks_gpu/probes reports what actually attached.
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

#define NG_HASH_BITS	8
#define NG_MAX_RESETS	32

enum ng_event {
	NG_EV_IOCTL = 0,	/* any amdgpu render-node ioctl	*/
	NG_EV_GEM_CREATE,	/* buffer object creation entered */
	NG_EV_GEM_CREATE_OK,	/* ...returned success		*/
	NG_EV_GEM_CREATE_FAIL,	/* ...returned error		*/
	NG_EV_GEM_CLOSE,	/* GEM handle close (DRM core)	*/
	NG_EV_GEM_VA,		/* GPU VM map/unmap		*/
	NG_EV_CS_SUBMIT,	/* command submission entered	*/
	NG_EV_CS_FAIL,		/* ...returned error		*/
	NG_EV_CTX,		/* context alloc/free ioctl	*/
	NG_EV_MMAP,		/* CPU mapping of GPU memory	*/
	NG_EV_KFD_IOCTL,	/* ROCm/KFD compute path	*/
	NG_EV_COUNT,
};

static const char *const ng_event_names[NG_EV_COUNT] = {
	"ioctl", "gem_create", "create_ok", "create_err", "gem_close",
	"gem_va", "cs_submit", "cs_err", "ctx", "mmap", "kfd",
};

struct ng_proc {
	struct hlist_node node;
	pid_t tgid;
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
static unsigned int ng_proc_count;

static struct ng_reset_event ng_resets[NG_MAX_RESETS];
static unsigned int ng_reset_head;	/* next slot */
static u64 ng_reset_total;

static struct dentry *ng_debugfs_dir;

/*
 * generic=1 probes DRM core's drm_ioctl instead of amdgpu's ioctl wrapper,
 * so per-process ioctl activity is visible with ANY DRM driver — e.g.
 * virtio-gpu inside a VM, or i915/xe on Intel machines. amdgpu- and
 * KFD-specific probes are still attempted and simply report "missing"
 * when that driver isn't present.
 */
static bool generic;
module_param(generic, bool, 0444);
MODULE_PARM_DESC(generic,
	"probe DRM core (drm_ioctl) instead of amdgpu's wrapper; works with any DRM driver");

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

	spin_lock_irqsave(&ng_lock, flags);
	p = ng_proc_lookup(tgid);
	if (!p) {
		p = kzalloc(sizeof(*p), GFP_ATOMIC);
		if (!p)
			goto out;
		p->tgid = tgid;
		get_task_comm(p->comm, current);
		p->first_seen = jiffies;
		hash_add(ng_procs, &p->node, tgid);
		ng_proc_count++;
	}
	p->counts[ev]++;
	p->last_seen = jiffies;
	ng_total_events++;
out:
	spin_unlock_irqrestore(&ng_lock, flags);
}

static int ng_pre_handler(struct kprobe *kp, struct pt_regs *regs)
{
	struct ng_probe *np = container_of(kp, struct ng_probe, kp);

	ng_account(np->event);
	return 0;
}

static int ng_reset_handler(struct kprobe *kp, struct pt_regs *regs)
{
	unsigned long flags;
	struct ng_reset_event *ev;

	spin_lock_irqsave(&ng_lock, flags);
	ev = &ng_resets[ng_reset_head];
	ng_reset_head = (ng_reset_head + 1) % NG_MAX_RESETS;
	ng_reset_total++;
	ev->when = jiffies;
	if (current && !(current->flags & PF_KTHREAD)) {
		ev->tgid = task_tgid_nr(current);
		get_task_comm(ev->comm, current);
	} else {
		ev->tgid = 0;
		strscpy(ev->comm, "[kernel]", sizeof(ev->comm));
	}
	spin_unlock_irqrestore(&ng_lock, flags);

	pr_warn("nooks_gpu: GPU reset entered (total %llu)\n", ng_reset_total);
	return 0;
}

#define NG_PROBE(sym, ev)						\
	{ .kp = { .symbol_name = sym, .pre_handler = ng_pre_handler },	\
	  .event = ev }

static struct ng_probe ng_probes[] = {
	/* must stay first: generic=1 rewrites this slot's symbol in init */
	NG_PROBE("amdgpu_drm_ioctl",		NG_EV_IOCTL),
	NG_PROBE("amdgpu_gem_create_ioctl",	NG_EV_GEM_CREATE),
	/*
	 * GEM handle close is dispatched by DRM core, not amdgpu, so this
	 * also counts closes from other DRM drivers if present; the live-BO
	 * estimate is only meaningful on single-GPU amdgpu systems.
	 */
	NG_PROBE("drm_gem_close_ioctl",		NG_EV_GEM_CLOSE),
	NG_PROBE("amdgpu_gem_va_ioctl",		NG_EV_GEM_VA),
	NG_PROBE("amdgpu_cs_ioctl",		NG_EV_CS_SUBMIT),
	NG_PROBE("amdgpu_ctx_ioctl",		NG_EV_CTX),
	NG_PROBE("amdgpu_mmap",			NG_EV_MMAP),
	NG_PROBE("kfd_ioctl",			NG_EV_KFD_IOCTL),
};

/*
 * Return-value pairing: a kretprobe per call we want success/failure
 * accounting for. The shadow-driver "tape" needs to know which creations
 * actually materialized state, not just that the ioctl was entered.
 */
struct ng_ret_probe {
	struct kretprobe rp;
	enum ng_event ev_ok;
	enum ng_event ev_fail;
	bool attached;
};

static int ng_ret_handler(struct kretprobe_instance *ri, struct pt_regs *regs)
{
	struct ng_ret_probe *nrp =
		container_of(get_kretprobe(ri), struct ng_ret_probe, rp);
	long ret = regs_return_value(regs);
	enum ng_event ev = ret == 0 ? nrp->ev_ok : nrp->ev_fail;

	if (ev != NG_EV_COUNT)		/* NG_EV_COUNT = don't count this case */
		ng_account(ev);
	return 0;
}

#define NG_RET_PROBE(sym, ok, fail)					\
	{ .rp = { .kp.symbol_name = sym, .handler = ng_ret_handler,	\
		  .maxactive = 64 },					\
	  .ev_ok = ok, .ev_fail = fail }

static struct ng_ret_probe ng_ret_probes[] = {
	NG_RET_PROBE("amdgpu_gem_create_ioctl",
		     NG_EV_GEM_CREATE_OK, NG_EV_GEM_CREATE_FAIL),
	/* successful submits are cs_submit - cs_err; only count failures */
	NG_RET_PROBE("amdgpu_cs_ioctl", NG_EV_COUNT, NG_EV_CS_FAIL),
};

static struct ng_probe ng_reset_probe = {
	.kp = {
		.symbol_name = "amdgpu_device_gpu_recover",
		.pre_handler = ng_reset_handler,
	},
};

/* ---------------- debugfs ---------------- */

static bool ng_task_alive(pid_t tgid)
{
	struct task_struct *task;

	rcu_read_lock();
	task = pid_task(find_vpid(tgid), PIDTYPE_TGID);
	rcu_read_unlock();
	return task != NULL;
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
		/* estimate; can drift negative on multi-DRM-driver systems */
		s64 live_bo = (s64)p->counts[NG_EV_GEM_CREATE_OK] -
			      (s64)p->counts[NG_EV_GEM_CLOSE];

		seq_printf(m, "%-8d %-16s %-6s %-10u %-9lld", p->tgid, p->comm,
			   ng_task_alive(p->tgid) ? "yes" : "no",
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

	for (i = 0; i < ARRAY_SIZE(ng_probes); i++)
		seq_printf(m, "%-28s %s\n", ng_probes[i].kp.symbol_name,
			   ng_probes[i].attached ? "attached" : "missing");
	for (i = 0; i < ARRAY_SIZE(ng_ret_probes); i++)
		seq_printf(m, "%-28s %s (ret)\n",
			   ng_ret_probes[i].rp.kp.symbol_name,
			   ng_ret_probes[i].attached ? "attached" : "missing");
	seq_printf(m, "%-28s %s\n", ng_reset_probe.kp.symbol_name,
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
		seq_printf(m, "age_ms=%-10u tgid=%-8d comm=%s\n",
			   jiffies_to_msecs(jiffies - ng_resets[idx].when),
			   ng_resets[idx].tgid, ng_resets[idx].comm);
	}
	spin_unlock_irqrestore(&ng_lock, flags);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(ng_resets);

static int ng_stats_show(struct seq_file *m, void *v)
{
	unsigned long flags;

	spin_lock_irqsave(&ng_lock, flags);
	seq_printf(m, "processes_tracked: %u\n", ng_proc_count);
	seq_printf(m, "total_events: %llu\n", ng_total_events);
	seq_printf(m, "total_resets: %llu\n", ng_reset_total);
	spin_unlock_irqrestore(&ng_lock, flags);
	return 0;
}
DEFINE_SHOW_ATTRIBUTE(ng_stats);

/* ---------------- module lifecycle ---------------- */

static void ng_unregister_probes(void)
{
	int i;

	for (i = 0; i < ARRAY_SIZE(ng_probes); i++)
		if (ng_probes[i].attached)
			unregister_kprobe(&ng_probes[i].kp);
	for (i = 0; i < ARRAY_SIZE(ng_ret_probes); i++)
		if (ng_ret_probes[i].attached)
			unregister_kretprobe(&ng_ret_probes[i].rp);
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

	if (generic)
		ng_probes[0].kp.symbol_name = "drm_ioctl";

	for (i = 0; i < ARRAY_SIZE(ng_probes); i++) {
		ret = register_kprobe(&ng_probes[i].kp);
		if (ret) {
			pr_info("nooks_gpu: probe %s unavailable (%d)\n",
				ng_probes[i].kp.symbol_name, ret);
			continue;
		}
		ng_probes[i].attached = true;
		attached++;
	}
	for (i = 0; i < ARRAY_SIZE(ng_ret_probes); i++) {
		ret = register_kretprobe(&ng_ret_probes[i].rp);
		if (ret) {
			pr_info("nooks_gpu: ret probe %s unavailable (%d)\n",
				ng_ret_probes[i].rp.kp.symbol_name, ret);
			continue;
		}
		ng_ret_probes[i].attached = true;
		attached++;
	}
	ret = register_kprobe(&ng_reset_probe.kp);
	if (!ret) {
		ng_reset_probe.attached = true;
		attached++;
	} else {
		pr_info("nooks_gpu: reset probe unavailable (%d)\n", ret);
	}

	if (!attached) {
		pr_err("nooks_gpu: no probes attached — is amdgpu loaded? (try generic=1 on non-AMD systems)\n");
		return -ENODEV;
	}

	ng_debugfs_dir = debugfs_create_dir("nooks_gpu", NULL);
	debugfs_create_file("processes", 0444, ng_debugfs_dir, NULL,
			    &ng_processes_fops);
	debugfs_create_file("probes", 0444, ng_debugfs_dir, NULL,
			    &ng_probes_fops);
	debugfs_create_file("resets", 0444, ng_debugfs_dir, NULL,
			    &ng_resets_fops);
	debugfs_create_file("stats", 0444, ng_debugfs_dir, NULL,
			    &ng_stats_fops);

	pr_info("nooks_gpu: loaded, %d/%zu probes attached\n", attached,
		ARRAY_SIZE(ng_probes) + ARRAY_SIZE(ng_ret_probes) + 1);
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
MODULE_DESCRIPTION("Per-process amdgpu state tracker (Nooks-GPU phase 1)");
