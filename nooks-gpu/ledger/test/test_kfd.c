/*
 * Drives the KFD ioctls nooks_gpu hooks, as libhsakmt would.
 * In a VM with no AMD GPU, alloc and create_queue must FAIL, so the
 * tracker should count the calls (hits) but record no objects.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <linux/kfd_ioctl.h>

int main(void)
{
	struct kfd_ioctl_get_version_args ver = { 0 };
	struct kfd_ioctl_alloc_memory_of_gpu_args alloc = {
		.va_addr = 0x7f0000000000ULL,
		.size = 2 << 20,
		.gpu_id = 1234,			/* no such GPU */
		.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM,
	};
	struct kfd_ioctl_create_queue_args q = {
		.gpu_id = 1234,
		.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
		.ring_size = 4096,
	};
	int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);

	if (fd < 0) {
		perror("open /dev/kfd");
		return 1;
	}
	if (ioctl(fd, AMDKFD_IOC_GET_VERSION, &ver) == 0)
		printf("KFD interface version %u.%u\n",
		       ver.major_version, ver.minor_version);
	for (int i = 0; i < 3; i++) {
		int r = ioctl(fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc);
		printf("alloc #%d -> %d (%s)\n", i, r,
		       r ? strerror(errno) : "ok");
	}
	printf("create_queue -> %d\n",
	       ioctl(fd, AMDKFD_IOC_CREATE_QUEUE, &q));
	close(fd);			/* should fire kfd_release */
	return 0;
}
