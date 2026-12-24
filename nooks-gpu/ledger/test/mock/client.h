/* SPDX-License-Identifier: MIT */
#ifndef NOOKS_MOCK_CLIENT_H
#define NOOKS_MOCK_CLIENT_H

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <linux/kfd_ioctl.h>

#define DIR "/sys/kernel/debug/nooks_ledger/"

enum { JOB_OK, JOB_ERR, JOB_ABORT, JOB_LATE, JOB_HANG, JOB_UNHANG, RESET, JOB_CANCELED };

static inline int mock_only(void)
{
	if (access("/sys/module/amdgpu_mock", F_OK) ||
	    !access("/sys/module/amdgpu", F_OK)) {
		fprintf(stderr, "run only in the mock-driver VM\n");
		return 0;
	}
	return 1;
}

struct row {
	unsigned long long key, a, b, c, d, generation;
	char comm[64];
};

static inline int parse_row(const char *line, char kind[32], int *tgid, struct row *r)
{
	char file[64], ring[32];
	unsigned long long age;

	return sscanf(line, "%31[^\t]\t%d\t%llx\t%llx\t%llx\t%llx\t%llx\t%llu\t%63[^\t]\t%31[^\t]\t%63[^\t]\t%llu",
		      kind, tgid, &r->key, &r->a, &r->b, &r->c, &r->d, &age,
		      file, ring, r->comm, &r->generation) == 12;
}

static inline int xioctl(int fd, unsigned long cmd, void *arg)
{
	return ioctl(fd, cmd, arg) ? -errno : 0;
}

static inline unsigned int gem_create(int fd, unsigned long long size, int domain)
{
	union drm_amdgpu_gem_create c = {
		.in = { .bo_size = size, .domains = domain },
	};

	return xioctl(fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c) ? 0 : c.out.handle;
}

static inline int gem_close(int fd, unsigned int handle)
{
	struct drm_gem_close c = { .handle = handle };

	return xioctl(fd, DRM_IOCTL_GEM_CLOSE, &c);
}

static inline int cs(int fd, int mode)
{
	union drm_amdgpu_cs c = { .in = { .ctx_id = mode } };

	return xioctl(fd, DRM_IOCTL_AMDGPU_CS, &c);
}

#endif
