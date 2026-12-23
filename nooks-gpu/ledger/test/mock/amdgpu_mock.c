// SPDX-License-Identifier: GPL-2.0
/*
 * amdgpu_mock: stand-in for amdgpu, for testing nooks_ledger in a VM.
 *
 * It registers a DRM render node and /dev/kfd whose handlers carry the same
 * names and arguments as amdgpu's, accept the same ioctls, and do just enough
 * for them to succeed. GEM handles, dma-buf import and the GPU scheduler are
 * the kernel's real ones. Never load it next to the real amdgpu.
 *
 * AMDGPU_CS uses ctx_id to choose what happens to the job (enum mock_job).
 */
#include <linux/miscdevice.h>
#include <linux/mmu_notifier.h>
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/version.h>
#include <uapi/linux/kfd_ioctl.h>
#include <drm/amdgpu_drm.h>
#include <drm/drm_drv.h>
#include <drm/drm_file.h>
#include <drm/drm_gem_shmem_helper.h>
#include <drm/drm_ioctl.h>
#include <drm/gpu_scheduler.h>

enum mock_job {
	MOCK_JOB_OK, MOCK_JOB_ERR, MOCK_JOB_ABORT, MOCK_JOB_LATE,
	MOCK_JOB_HANG, MOCK_JOB_UNHANG, MOCK_RESET, MOCK_JOB_CANCELED
};

struct mock_device {
	struct drm_device drm;
	struct drm_gpu_scheduler sched;
	struct drm_sched_entity entity;
	struct dma_fence *hung;
};

struct mock_sched_job {
	struct drm_sched_job base;
	enum mock_job mode;
};

#define to_mock(dev)	container_of(dev, struct mock_device, drm)

static struct platform_device *mock_pdev;
static atomic_t mock_ids = ATOMIC_INIT(0);

/* Hooked by name, so they must stay real, external, uninlined functions. */
int amdgpu_gem_create_ioctl(struct drm_device *dev, void *data,
			    struct drm_file *filp);
int amdgpu_gem_userptr_ioctl(struct drm_device *dev, void *data,
			     struct drm_file *filp);
int amdgpu_gem_va_ioctl(struct drm_device *dev, void *data,
			struct drm_file *filp);
int amdgpu_ctx_ioctl(struct drm_device *dev, void *data,
		     struct drm_file *filp);
int amdgpu_device_gpu_recover(void *adev, void *job, void *reset_context);
void amdgpu_driver_postclose_kms(struct drm_device *dev,
				 struct drm_file *file_priv);
int kfd_ioctl_alloc_memory_of_gpu(struct file *filep, void *p, void *data);
int kfd_ioctl_free_memory_of_gpu(struct file *filep, void *p, void *data);
int kfd_ioctl_create_queue(struct file *filep, void *p, void *data);
int kfd_ioctl_destroy_queue(struct file *filep, void *p, void *data);
int kfd_ioctl_import_dmabuf(struct file *filep, void *p, void *data);
int kfd_ioctl_update_queue(struct file *filep, void *p, void *data);
void kfd_process_notifier_release(struct mmu_notifier *mn,
				  struct mm_struct *mm);

/* ---------- DRM ---------- */

static int mock_new_handle(struct drm_device *dev, struct drm_file *filp,
			   size_t size, u32 *handle)
{
	struct drm_gem_shmem_object *shmem;
	int r;

	if (!size)
		return -EINVAL;
	shmem = drm_gem_shmem_create(dev, PAGE_ALIGN(size));
	if (IS_ERR(shmem))
		return PTR_ERR(shmem);
	r = drm_gem_handle_create(filp, &shmem->base, handle);
	drm_gem_object_put(&shmem->base);
	return r;
}

noinline int amdgpu_gem_create_ioctl(struct drm_device *dev, void *data,
				     struct drm_file *filp)
{
	union drm_amdgpu_gem_create *args = data;
	u32 handle;
	int r;

	r = mock_new_handle(dev, filp, args->in.bo_size, &handle);
	if (r)
		return r;
	memset(args, 0, sizeof(*args));
	args->out.handle = handle;
	return 0;
}

noinline int amdgpu_gem_userptr_ioctl(struct drm_device *dev, void *data,
				      struct drm_file *filp)
{
	struct drm_amdgpu_gem_userptr *args = data;

	return mock_new_handle(dev, filp, args->size, &args->handle);
}

noinline int amdgpu_gem_va_ioctl(struct drm_device *dev, void *data,
				 struct drm_file *filp)
{
	struct drm_amdgpu_gem_va *args = data;

	if (!args->map_size)
		return -EINVAL;
	args->va_address &= 0x0000ffffffffffffULL;	/* as amdgpu does */
	return 0;
}

noinline int amdgpu_ctx_ioctl(struct drm_device *dev, void *data,
			      struct drm_file *filp)
{
	union drm_amdgpu_ctx *args = data;

	switch (args->in.op) {
	case AMDGPU_CTX_OP_ALLOC_CTX:
		args->out.alloc.ctx_id = atomic_inc_return(&mock_ids);
		return 0;
	case AMDGPU_CTX_OP_FREE_CTX:
	case AMDGPU_CTX_OP_QUERY_STATE:
		return 0;
	}
	return -EINVAL;
}

noinline int amdgpu_device_gpu_recover(void *adev, void *job,
				       void *reset_context)
{
	barrier();
	return 0;
}

static const char *mock_fence_name(struct dma_fence *f)
{
	return "mock";
}

static const struct dma_fence_ops mock_fence_ops = {
	.get_driver_name = mock_fence_name,
	.get_timeline_name = mock_fence_name,
};
static DEFINE_SPINLOCK(mock_fence_lock);

static struct dma_fence *mock_run_job(struct drm_sched_job *base)
{
	struct mock_sched_job *job =
		container_of(base, struct mock_sched_job, base);
	struct mock_device *mock =
		container_of(base->sched, struct mock_device, sched);
	struct dma_fence *f;

	switch (job->mode) {
	case MOCK_JOB_ERR:
		return ERR_PTR(-EIO);
	case MOCK_JOB_CANCELED:	/* amdgpu_job_run() after VRAM was lost */
		dma_fence_set_error(&base->s_fence->finished, -ECANCELED);
		return NULL;
	case MOCK_JOB_HANG:
		f = kzalloc(sizeof(*f), GFP_KERNEL);
		if (!f)
			return ERR_PTR(-ENOMEM);
		dma_fence_init(f, &mock_fence_ops, &mock_fence_lock,
			       dma_fence_context_alloc(1), 1);
		/* The ioctl thread may release the fence as soon as it sees it. */
		smp_store_release(&mock->hung, dma_fence_get(f));
		return f;
	default:
		return dma_fence_get_stub();
	}
}

static void mock_free_job(struct drm_sched_job *base)
{
	drm_sched_job_cleanup(base);
	kfree(container_of(base, struct mock_sched_job, base));
}

static const struct drm_sched_backend_ops mock_sched_ops = {
	.run_job = mock_run_job,
	.free_job = mock_free_job,
};

static int mock_job_init(struct mock_device *mock, struct mock_sched_job *job,
			 struct drm_file *filp)
{
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 17, 0)
	return drm_sched_job_init(&job->base, &mock->entity, 1, filp,
				  filp->client_id);
#else
	return drm_sched_job_init(&job->base, &mock->entity, 1, filp);
#endif
}

static int mock_sched_start(struct mock_device *mock, struct device *dev)
{
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 15, 0)
	const struct drm_sched_init_args args = {
		.ops = &mock_sched_ops,
		.num_rqs = DRM_SCHED_PRIORITY_COUNT,
		.credit_limit = 16,
		.timeout = MAX_SCHEDULE_TIMEOUT,
		.name = "mock_gfx",
		.dev = dev,
	};

	return drm_sched_init(&mock->sched, &args);
#else
	return drm_sched_init(&mock->sched, &mock_sched_ops, NULL,
			      DRM_SCHED_PRIORITY_COUNT, 16, 0,
			      MAX_SCHEDULE_TIMEOUT, NULL, NULL, "mock_gfx",
			      dev);
#endif
}

static int mock_cs_ioctl(struct drm_device *dev, void *data,
			 struct drm_file *filp)
{
	union drm_amdgpu_cs *args = data;
	struct mock_device *mock = to_mock(dev);
	enum mock_job mode = args->in.ctx_id;
	struct mock_sched_job *job;
	int r;

	if (mode == MOCK_RESET)
		return amdgpu_device_gpu_recover(mock, NULL, NULL);
	if (mode == MOCK_JOB_UNHANG) {
		struct dma_fence *f = xchg(&mock->hung, NULL);

		if (!f)
			return -ENOENT;
		dma_fence_signal(f);
		dma_fence_put(f);
		return 0;
	}

	job = kzalloc(sizeof(*job), GFP_KERNEL);
	if (!job)
		return -ENOMEM;
	job->mode = mode;
	r = mock_job_init(mock, job, filp);
	if (r) {
		kfree(job);
		return r;
	}
	drm_sched_job_arm(&job->base);

	switch (mode) {
	case MOCK_JOB_LATE:	/* finishes behind the tracker's back */
		dma_fence_signal(&job->base.s_fence->finished);
		mock_free_job(&job->base);
		return 0;
	case MOCK_JOB_ABORT:	/* like -EAGAIN in amdgpu_cs_submit() */
		mock_free_job(&job->base);
		return -EAGAIN;
	default:
		drm_sched_entity_push_job(&job->base);
		return 0;
	}
}

noinline void amdgpu_driver_postclose_kms(struct drm_device *dev,
					  struct drm_file *file_priv)
{
	barrier();
}

static const struct drm_ioctl_desc mock_ioctls[] = {
	DRM_IOCTL_DEF_DRV(AMDGPU_GEM_CREATE, amdgpu_gem_create_ioctl,
			  DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(AMDGPU_CTX, amdgpu_ctx_ioctl, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(AMDGPU_CS, mock_cs_ioctl, DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(AMDGPU_GEM_VA, amdgpu_gem_va_ioctl,
			  DRM_RENDER_ALLOW),
	DRM_IOCTL_DEF_DRV(AMDGPU_GEM_USERPTR, amdgpu_gem_userptr_ioctl,
			  DRM_RENDER_ALLOW),
};

DEFINE_DRM_GEM_FOPS(mock_fops);

static const struct drm_driver mock_driver = {
	.driver_features = DRIVER_GEM | DRIVER_RENDER,
	.postclose = amdgpu_driver_postclose_kms,
	.ioctls = mock_ioctls,
	.num_ioctls = ARRAY_SIZE(mock_ioctls),
	.fops = &mock_fops,
	.name = "amdgpu",
	.desc = "amdgpu mock for nooks_ledger",
	.major = 3,
};

/* ---------- KFD ---------- */

noinline int kfd_ioctl_alloc_memory_of_gpu(struct file *filep, void *p,
					   void *data)
{
	struct kfd_ioctl_alloc_memory_of_gpu_args *args = data;

	if (!args->size)
		return -EINVAL;
	args->handle = ((u64)args->gpu_id << 32) | atomic_inc_return(&mock_ids);
	return 0;
}

noinline int kfd_ioctl_free_memory_of_gpu(struct file *filep, void *p,
					  void *data)
{
	struct kfd_ioctl_free_memory_of_gpu_args *args = data;

	return args->handle ? 0 : -EINVAL;
}

noinline int kfd_ioctl_create_queue(struct file *filep, void *p, void *data)
{
	struct kfd_ioctl_create_queue_args *args = data;

	args->queue_id = atomic_inc_return(&mock_ids);
	return 0;
}

noinline int kfd_ioctl_destroy_queue(struct file *filep, void *p, void *data)
{
	barrier();
	return 0;
}

noinline int kfd_ioctl_update_queue(struct file *filep, void *p, void *data)
{
	barrier();
	return 0;
}

noinline int kfd_ioctl_import_dmabuf(struct file *filep, void *p, void *data)
{
	struct kfd_ioctl_import_dmabuf_args *args = data;

	args->handle = ((u64)args->gpu_id << 32) | atomic_inc_return(&mock_ids);
	return 0;
}

/* Like kfd_process: one per address space, alive until that exits. */
struct mock_process {
	struct mmu_notifier mn;
	bool held;
};

static DEFINE_MUTEX(mock_process_lock);

static struct mmu_notifier *mock_process_alloc(struct mm_struct *mm)
{
	struct mock_process *p = kzalloc(sizeof(*p), GFP_KERNEL);

	return p ? &p->mn : ERR_PTR(-ENOMEM);
}

static void mock_process_free(struct mmu_notifier *mn)
{
	kfree(container_of(mn, struct mock_process, mn));
}

noinline void kfd_process_notifier_release(struct mmu_notifier *mn,
					   struct mm_struct *mm)
{
	mmu_notifier_put(mn);
}

static const struct mmu_notifier_ops mock_process_ops = {
	.release = kfd_process_notifier_release,
	.alloc_notifier = mock_process_alloc,
	.free_notifier = mock_process_free,
};

static int mock_kfd_open(struct inode *inode, struct file *filep)
{
	struct mmu_notifier *mn;
	struct mock_process *p;

	mutex_lock(&mock_process_lock);
	mn = mmu_notifier_get(&mock_process_ops, current->mm);
	if (IS_ERR(mn)) {
		mutex_unlock(&mock_process_lock);
		return PTR_ERR(mn);
	}
	p = container_of(mn, struct mock_process, mn);
	if (p->held)
		mmu_notifier_put(mn);	/* keep just the first reference */
	p->held = true;
	filep->private_data = p;
	mutex_unlock(&mock_process_lock);
	return 0;
}

static long mock_kfd_ioctl(struct file *filep, unsigned int cmd,
			   unsigned long arg)
{
	int (*func)(struct file *filep, void *p, void *data);
	u8 data[128] __aligned(8) = { 0 };
	int r;

	/* By number, as KFD does: argument structs grow between kernels. */
	switch (_IOC_NR(cmd)) {
	case _IOC_NR(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU):
		func = kfd_ioctl_alloc_memory_of_gpu;
		break;
	case _IOC_NR(AMDKFD_IOC_FREE_MEMORY_OF_GPU):
		func = kfd_ioctl_free_memory_of_gpu;
		break;
	case _IOC_NR(AMDKFD_IOC_IMPORT_DMABUF):
		func = kfd_ioctl_import_dmabuf;
		break;
	case _IOC_NR(AMDKFD_IOC_UPDATE_QUEUE):
		func = kfd_ioctl_update_queue;
		break;
	case _IOC_NR(AMDKFD_IOC_CREATE_QUEUE):
		func = kfd_ioctl_create_queue;
		break;
	case _IOC_NR(AMDKFD_IOC_DESTROY_QUEUE):
		func = kfd_ioctl_destroy_queue;
		break;
	default:
		return -ENOTTY;
	}
	if (_IOC_SIZE(cmd) > sizeof(data))
		return -EINVAL;
	if (copy_from_user(data, (void __user *)arg, _IOC_SIZE(cmd)))
		return -EFAULT;
	r = func(filep, filep->private_data, data);
	if (copy_to_user((void __user *)arg, data, _IOC_SIZE(cmd)))
		return -EFAULT;
	return r;
}

static const struct file_operations mock_kfd_fops = {
	.owner = THIS_MODULE,
	.open = mock_kfd_open,
	.unlocked_ioctl = mock_kfd_ioctl,
};

static struct miscdevice mock_kfd = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "kfd",
	.fops = &mock_kfd_fops,
};

/* ---------- probe / remove ---------- */

static int mock_probe(struct platform_device *pdev)
{
	struct drm_gpu_scheduler *list[1];
	struct mock_device *mock;
	int r;

	mock = devm_drm_dev_alloc(&pdev->dev, &mock_driver, struct mock_device,
				  drm);
	if (IS_ERR(mock))
		return PTR_ERR(mock);
	platform_set_drvdata(pdev, mock);

	r = mock_sched_start(mock, &pdev->dev);
	if (r)
		return r;
	list[0] = &mock->sched;
	r = drm_sched_entity_init(&mock->entity, DRM_SCHED_PRIORITY_NORMAL,
				  list, 1, NULL);
	if (r)
		goto err_sched;
	r = drm_dev_register(&mock->drm, 0);
	if (r)
		goto err_entity;
	r = misc_register(&mock_kfd);
	if (r)
		goto err_drm;
	return 0;

err_drm:
	drm_dev_unregister(&mock->drm);
err_entity:
	drm_sched_entity_destroy(&mock->entity);
err_sched:
	drm_sched_fini(&mock->sched);
	return r;
}

static void mock_shutdown(struct platform_device *pdev)
{
	struct mock_device *mock = platform_get_drvdata(pdev);

	misc_deregister(&mock_kfd);
	drm_dev_unregister(&mock->drm);
	drm_sched_entity_destroy(&mock->entity);
	drm_sched_fini(&mock->sched);
}

static struct platform_driver mock_platform_driver = {
	.probe = mock_probe,
	.driver.name = "amdgpu",
};

static int __init mock_init(void)
{
	int r = platform_driver_register(&mock_platform_driver);

	if (r)
		return r;
	mock_pdev = platform_device_register_simple("amdgpu", -1, NULL, 0);
	if (IS_ERR(mock_pdev)) {
		platform_driver_unregister(&mock_platform_driver);
		return PTR_ERR(mock_pdev);
	}
	return 0;
}

static void __exit mock_exit(void)
{
	if (platform_get_drvdata(mock_pdev))
		mock_shutdown(mock_pdev);
	platform_device_unregister(mock_pdev);
	platform_driver_unregister(&mock_platform_driver);
	mmu_notifier_synchronize();
}

module_init(mock_init);
module_exit(mock_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("amdgpu stand-in for testing nooks_ledger");
