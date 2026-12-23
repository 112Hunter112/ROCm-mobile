/*
 * Drives amdgpu_mock through real ioctls and checks what nooks_ledger
 * recorded. Run as root in a VM with both modules loaded. With the argument
 * "hold" it only creates some state and keeps it until killed.
 */
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <drm/amdgpu_drm.h>
#include <drm/drm.h>
#include <linux/kfd_ioctl.h>

#define DIR "/sys/kernel/debug/nooks_ledger/"

enum { JOB_OK, JOB_ERR, JOB_ABORT, JOB_LATE, JOB_HANG, JOB_UNHANG, RESET, JOB_CANCELED };

static int failures;

#define CHECK(cond) do { \
	if (!(cond)) { \
		failures++; \
		printf("FAIL line %d: %s\n", __LINE__, #cond); \
	} \
} while (0)

struct row {
	unsigned long long key, a, b, c, d, generation;
	char comm[64];
};

/* Count this process's rows of @kind; fill @out with the row keyed @key. */
static int rows(const char *kind, unsigned long long key, struct row *out)
{
	char line[512], k[32], file[64], ring[32];
	unsigned long long age;
	struct row r;
	int tgid, n = 0;
	FILE *f = fopen(DIR "objects", "r");

	if (!f) {
		perror("objects");
		exit(1);
	}
	while (fgets(line, sizeof(line), f)) {
		if (sscanf(line, "%31[^\t]\t%d\t%llx\t%llx\t%llx\t%llx\t%llx\t%llu\t%63[^\t]\t%31[^\t]\t%63[^\t]\t%llu",
			   k, &tgid, &r.key, &r.a, &r.b, &r.c, &r.d, &age,
			   file, ring, r.comm, &r.generation) != 12)
			continue;
		if (tgid != getpid() || strcmp(k, kind))
			continue;
		n++;
		if (out && (r.key == key || (!key && !strcmp(kind, "job"))))
			*out = r;
	}
	fclose(f);
	return n;
}

static long long stat_of(const char *name)
{
	char buf[8192], *p;
	FILE *f = fopen(DIR "stats", "r");
	size_t n;

	if (!f) {
		perror("stats");
		exit(1);
	}
	n = fread(buf, 1, sizeof(buf) - 1, f);
	fclose(f);
	buf[n] = 0;
	p = strstr(buf, name);
	return p ? atoll(p + strlen(name) + 1) : -1;
}

static int xioctl(int fd, unsigned long cmd, void *arg)
{
	return ioctl(fd, cmd, arg) ? -errno : 0;
}

static unsigned int gem_create(int fd, unsigned long long size, int domain)
{
	union drm_amdgpu_gem_create c = {
		.in = { .bo_size = size, .domains = domain },
	};

	return xioctl(fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &c) ? 0 : c.out.handle;
}

static int gem_close(int fd, unsigned int handle)
{
	struct drm_gem_close c = { .handle = handle };

	return xioctl(fd, DRM_IOCTL_GEM_CLOSE, &c);
}

static int va(int fd, int op, unsigned int handle, unsigned long long addr,
	      unsigned long long size, unsigned long long off)
{
	struct drm_amdgpu_gem_va v = {
		.handle = handle, .operation = op, .va_address = addr,
		.map_size = size, .offset_in_bo = off,
	};

	return xioctl(fd, DRM_IOCTL_AMDGPU_GEM_VA, &v);
}

static int cs(int fd, int mode)
{
	union drm_amdgpu_cs c = { .in = { .ctx_id = mode } };

	return xioctl(fd, DRM_IOCTL_AMDGPU_CS, &c);
}

enum outcome { DONE, ERROR, LATE, ABORTED, OUTCOMES };

static int counts(long long n[OUTCOMES])
{
	char line[256];
	FILE *f = fopen(DIR "stats", "r");

	if (!f)
		return -1;
	while (fgets(line, sizeof(line), f)) {
		if (sscanf(line, "jobs_done=%lld jobs_err=%lld jobs_late=%lld jobs_aborted=%lld",
			   &n[DONE], &n[ERROR], &n[LATE], &n[ABORTED]) == OUTCOMES) {
			fclose(f);
			return 0;
		}
	}
	fclose(f);
	return -1;
}

/* A single submitter lets us match each injection to exactly one outcome. */
static int fault_trial(int fd, int mode, enum outcome expected)
{
	long long before[OUTCOMES], after[OUTCOMES];
	int i, j, ret;

	if (counts(before) || cs(fd, mode) != (mode == JOB_ABORT ? -EAGAIN : 0))
		return -1;
	if (mode == JOB_HANG) {
		if (rows("job", 0, NULL) != 1 || cs(fd, RESET) ||
		    rows("job", 0, NULL) != 1)
			return -1;
		/* The scheduler may not have published the held fence yet. */
		for (i = 0; i < 2000; i++) {
			ret = cs(fd, JOB_UNHANG);
			if (ret != -ENOENT)
				break;
			usleep(1000);
		}
		if (ret)
			return -1;
	}
	for (i = 0; i < 2000; i++) {
		if (counts(after))
			return -1;
		if (after[expected] != before[expected])
			break;
		usleep(1000);
	}
	before[expected]++;
	for (j = 0; j < OUTCOMES; j++)
		if (after[j] != before[j])
			return -1;
	return rows("job", 0, NULL) == 0 ? 0 : -1;
}

/* After 40 markers the 32-entry ring must contain only our last 32. */
static int reset_window(unsigned long long first)
{
	FILE *f = fopen(DIR "resets", "r");
	char line[512];
	unsigned long long seq, when, prev = 0, last = 0;
	int owner, buffers, jobs, n = 0;

	if (!f)
		return -1;
	if (!fgets(line, sizeof(line), f))
		goto bad;
	while (fgets(line, sizeof(line), f)) {
		if (sscanf(line, "%llu %llu device %d %d 0 0 0 0 0 0 %d",
			   &seq, &when, &owner, &buffers, &jobs) != 5 ||
		    owner != getpid() || buffers != 1 || jobs != 1 ||
		    (!n && seq != first) || (n && (seq != prev + 1 || when <= last)))
			goto bad;
		prev = seq;
		last = when;
		n++;
	}
	if (n == 32 && !ferror(f)) {
		fclose(f);
		return 0;
	}
bad:
	fclose(f);
	return -1;
}

static int test_faults(int fd)
{
	static const struct {
		const char *name;
		int mode;
		enum outcome outcome;
	} cases[] = {
		{ "normal", JOB_OK, DONE },
		{ "io_error", JOB_ERR, ERROR },
		{ "cancel", JOB_CANCELED, ERROR },
		{ "abort", JOB_ABORT, ABORTED },
		{ "late", JOB_LATE, LATE },
		{ "hold_reset_release", JOB_HANG, DONE },
	};
	const char *labels[] = { "done", "error", "late", "aborted" };
	unsigned int h = gem_create(fd, 4096, AMDGPU_GEM_DOMAIN_GTT);
	unsigned int i, j;
	unsigned long long seq, start = 0;
	char line[512];
	FILE *f = fopen(DIR "resets", "r");

	if (!h || !f)
		return 1;
	while (fgets(line, sizeof(line), f))
		if (sscanf(line, "%llu", &seq) == 1)
			start = seq + 1;
	fclose(f);
	for (i = 0; i < 40; i++) {
		for (j = 0; j < sizeof(cases) / sizeof(cases[0]); j++) {
			if (fault_trial(fd, cases[j].mode, cases[j].outcome)) {
				printf("FAIL fault %s trial %u\n", cases[j].name, i + 1);
				return 1;
			}
		}
	}
	if (reset_window(start + i - 32) || gem_close(fd, h) || stat_of("objects") != 0)
		return 1;
	for (j = 0; j < sizeof(cases) / sizeof(cases[0]); j++)
		printf("fault case=%s outcome=%s verified=%u\n",
		       cases[j].name, labels[cases[j].outcome], i);
	puts("fault reset window: 32/32 markers verified");
	return 0;
}

static void test_gem(int fd)
{
	struct row r = { 0 };
	unsigned int h = gem_create(fd, 1 << 20, AMDGPU_GEM_DOMAIN_VRAM);
	struct drm_amdgpu_gem_userptr u = { .addr = 0x10000, .size = 8192 };
	long long unknown;

	CHECK(h);
	CHECK(rows("buf_drm", h, &r) == 1);
	CHECK(r.a == 1 << 20 && r.b == AMDGPU_GEM_DOMAIN_VRAM);
	CHECK(r.generation != 0);
	CHECK(!gem_create(fd, 0, 0));		/* fails: nothing recorded */
	CHECK(rows("buf_drm", 0, NULL) == 1);

	CHECK(!xioctl(fd, DRM_IOCTL_AMDGPU_GEM_USERPTR, &u));
	CHECK(rows("userptr", u.handle, &r) == 1);
	CHECK(r.a == 8192 && r.b == 0x10000);

	unknown = stat_of("unknown_frees");
	CHECK(!gem_close(fd, h) && !gem_close(fd, u.handle));
	CHECK(gem_close(fd, 9999));
	CHECK(rows("buf_drm", 0, NULL) == 0 && rows("userptr", 0, NULL) == 0);
	CHECK(stat_of("unknown_frees") == unknown);
}

static void test_import(int fd)
{
	int other = open("/dev/dri/renderD128", O_RDWR);
	struct drm_prime_handle p = { 0 }, q = { 0 };
	struct row r = { 0 };

	p.handle = gem_create(fd, 4096, AMDGPU_GEM_DOMAIN_GTT);
	CHECK(!xioctl(fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &p));
	q.fd = p.fd;
	CHECK(!xioctl(fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &q));
	CHECK(q.handle == p.handle);
	CHECK(rows("import", 0, NULL) == 0);	/* own buffer: not an import */
	CHECK(!xioctl(other, DRM_IOCTL_PRIME_FD_TO_HANDLE, &q));
	CHECK(rows("import", q.handle, &r) == 1 && r.key == q.handle);
	CHECK(!gem_close(other, q.handle));
	CHECK(rows("import", 0, NULL) == 0);
	CHECK(rows("buf_drm", 0, NULL) == 1);	/* same handle, other file */
	CHECK(!gem_close(fd, p.handle));
	close(p.fd);
	close(other);
}

static void test_va(int fd)
{
	unsigned int h = gem_create(fd, 1 << 20, AMDGPU_GEM_DOMAIN_VRAM);
	unsigned int h2 = gem_create(fd, 1 << 20, AMDGPU_GEM_DOMAIN_VRAM);
	struct row r = { 0 };

	CHECK(!va(fd, AMDGPU_VA_OP_MAP, h, 0x100000, 0x10000, 0x1000));
	CHECK(rows("map", 0x100000, &r) == 1);
	CHECK(r.a == 0x10000 && r.b == h && r.d == 0x1000);

	/* Punch a hole: head and tail survive, tail keeps its offset. */
	CHECK(!va(fd, AMDGPU_VA_OP_CLEAR, 0, 0x104000, 0x4000, 0));
	CHECK(rows("map", 0x100000, &r) == 2);
	CHECK(r.a == 0x4000 && r.d == 0x1000);
	rows("map", 0x108000, &r);
	CHECK(r.key == 0x108000 && r.a == 0x8000 && r.d == 0x9000);

	/* Replace across the head's end and the hole with another buffer. */
	CHECK(!va(fd, AMDGPU_VA_OP_REPLACE, h2, 0x102000, 0x4000, 0));
	CHECK(rows("map", 0x100000, &r) == 3);
	CHECK(r.a == 0x2000 && r.b == h);
	rows("map", 0x102000, &r);
	CHECK(r.a == 0x4000 && r.b == h2);

	/* Non-canonical bits are stripped by the driver, not left in the key. */
	CHECK(!va(fd, AMDGPU_VA_OP_MAP, h2, 0xffff800000200000ULL, 0x1000, 0));
	CHECK(rows("map", 0x800000200000ULL, &r) == 4);
	CHECK(r.key == 0x800000200000ULL);
	CHECK(!va(fd, AMDGPU_VA_OP_UNMAP, h2, 0x800000200000ULL, 0x1000, 0));

	CHECK(!gem_close(fd, h));		/* takes its two pieces along */
	CHECK(rows("map", 0, NULL) == 1);
	CHECK(!gem_close(fd, h2));
	CHECK(rows("map", 0, NULL) == 0);
}

static void test_ctx(int fd)
{
	union drm_amdgpu_ctx c = {
		.in = { .op = AMDGPU_CTX_OP_ALLOC_CTX, .priority = -512 },
	};
	struct row r = { 0 };
	unsigned int id;

	CHECK(!xioctl(fd, DRM_IOCTL_AMDGPU_CTX, &c));
	id = c.out.alloc.ctx_id;
	CHECK(rows("ctx", id, &r) == 1 && (long long)r.a == -512);
	memset(&c, 0, sizeof(c));
	c.in.op = AMDGPU_CTX_OP_QUERY_STATE;
	c.in.ctx_id = id;
	CHECK(!xioctl(fd, DRM_IOCTL_AMDGPU_CTX, &c));
	CHECK(rows("ctx", 0, NULL) == 1);
	memset(&c, 0, sizeof(c));
	c.in.op = AMDGPU_CTX_OP_FREE_CTX;
	c.in.ctx_id = id;
	CHECK(!xioctl(fd, DRM_IOCTL_AMDGPU_CTX, &c));
	CHECK(rows("ctx", 0, NULL) == 0);
}

static void test_jobs(int fd)
{
	struct row job = { 0 };
	long long done = stat_of("jobs_done"), err = stat_of("jobs_err");
	long long late = stat_of("jobs_late"), gone = stat_of("jobs_aborted");
	int i;

	for (i = 0; i < 100; i++)
		CHECK(!cs(fd, JOB_OK));
	CHECK(!cs(fd, JOB_ERR));
	CHECK(!cs(fd, JOB_CANCELED));	/* a reset lost it: not "done" */
	CHECK(!cs(fd, JOB_LATE));
	CHECK(cs(fd, JOB_ABORT) == -EAGAIN);
	usleep(200000);
	CHECK(rows("job", 0, NULL) == 0);	/* none left "in flight" */
	CHECK(stat_of("jobs_done") + stat_of("jobs_late") == done + late + 101);
	CHECK(stat_of("jobs_err") == err + 2);
	CHECK(stat_of("jobs_aborted") == gone + 1);

	CHECK(!cs(fd, JOB_HANG));
	usleep(200000);
	CHECK(rows("job", 0, NULL) == 1);	/* a hung job does stay */
	CHECK(rows("job", 0, &job) == 1);
	CHECK(job.key != 0 && job.key == job.generation);
	CHECK(!cs(fd, JOB_UNHANG));
	usleep(200000);
	CHECK(rows("job", 0, NULL) == 0);
}

static void test_kfd(void)
{
	int fd = open("/dev/kfd", O_RDWR);
	struct kfd_ioctl_alloc_memory_of_gpu_args m = {
		.va_addr = 0x7f0000000000ULL, .size = 2 << 20, .gpu_id = 1234,
		.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM,
	}, bad = { .gpu_id = 1 };
	struct kfd_ioctl_create_queue_args q = {
		.gpu_id = 1234, .ring_size = 4096, .ring_base_address = 0xabc000,
		.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
	};
	struct kfd_ioctl_free_memory_of_gpu_args f;
	struct kfd_ioctl_destroy_queue_args dq;
	struct kfd_ioctl_import_dmabuf_args im = {
		.gpu_id = 1234, .va_addr = 0x5000,
	};
	struct kfd_ioctl_update_queue_args uq = {
		.ring_size = 8192, .ring_base_address = 0xdef000,
	};
	long long unknown = stat_of("unknown_frees");
	struct row r = { 0 };
	int fd2;

	CHECK(fd >= 0);
	CHECK(!xioctl(fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &m));
	CHECK(xioctl(fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &bad) == -EINVAL);
	CHECK(rows("buf_kfd", m.handle, &r) == 1);
	CHECK(r.a == 2 << 20 && r.c == m.va_addr && r.d == 1234);
	CHECK(!xioctl(fd, AMDKFD_IOC_CREATE_QUEUE, &q));
	CHECK(rows("queue", q.queue_id, &r) == 1);
	CHECK(r.b == 4096 && r.c == 0xabc000);

	dq.queue_id = q.queue_id;
	f.handle = m.handle;
	CHECK(!xioctl(fd, AMDKFD_IOC_DESTROY_QUEUE, &dq));
	CHECK(!xioctl(fd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f));
	CHECK(rows("queue", 0, NULL) == 0 && rows("buf_kfd", 0, NULL) == 0);

	/* A second open is the same process: free through either fd. */
	fd2 = open("/dev/kfd", O_RDWR);
	CHECK(!xioctl(fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &m));
	CHECK(!xioctl(fd, AMDKFD_IOC_CREATE_QUEUE, &q));
	CHECK(!xioctl(fd, AMDKFD_IOC_IMPORT_DMABUF, &im));
	CHECK(rows("import", im.handle, &r) == 1 && r.c == 0x5000);
	uq.queue_id = q.queue_id;
	CHECK(!xioctl(fd, AMDKFD_IOC_UPDATE_QUEUE, &uq));
	CHECK(rows("queue", q.queue_id, &r) == 1);
	CHECK(r.b == 8192 && r.c == 0xdef000);
	close(fd);				/* frees nothing in KFD */
	CHECK(rows("queue", 0, NULL) == 1 && rows("buf_kfd", 0, NULL) == 1);
	f.handle = m.handle;
	CHECK(!xioctl(fd2, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f));
	f.handle = im.handle;
	CHECK(!xioctl(fd2, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f));
	dq.queue_id = q.queue_id;
	CHECK(!xioctl(fd2, AMDKFD_IOC_DESTROY_QUEUE, &dq));
	CHECK(rows("queue", 0, NULL) == 0 && rows("buf_kfd", 0, NULL) == 0);
	CHECK(rows("import", 0, NULL) == 0);
	CHECK(stat_of("unknown_frees") == unknown);
	close(fd2);
}

/* Exit with state still allocated: process teardown must clear it. */
static void test_kfd_exit(void)
{
	long long before = stat_of("objects");
	int status;
	pid_t pid = fork();

	if (!pid) {
		struct kfd_ioctl_alloc_memory_of_gpu_args m = {
			.size = 4096, .gpu_id = 1,
			.flags = KFD_IOC_ALLOC_MEM_FLAGS_GTT,
		};
		int fd = open("/dev/kfd", O_RDWR);

		_exit(xioctl(fd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &m) ||
		      stat_of("objects") != before + 1);
	}
	waitpid(pid, &status, 0);
	CHECK(WIFEXITED(status) && !WEXITSTATUS(status));
	CHECK(stat_of("objects") == before);
}

static void test_close_drops_all(void)
{
	int fd = open("/dev/dri/renderD128", O_RDWR);
	unsigned int h = gem_create(fd, 4096, AMDGPU_GEM_DOMAIN_VRAM);

	CHECK(!va(fd, AMDGPU_VA_OP_MAP, h, 0x100000, 0x1000, 0));
	CHECK(rows("buf_drm", 0, NULL) == 1 && rows("map", 0, NULL) == 1);
	close(fd);
	CHECK(rows("buf_drm", 0, NULL) == 0 && rows("map", 0, NULL) == 0);
}

static void *named_thread(void *arg)
{
	prctl(PR_SET_NAME, "worker");
	return (void *)(unsigned long)gem_create(*(int *)arg, 4096,
						 AMDGPU_GEM_DOMAIN_GTT);
}

static void test_thread_name(int fd)
{
	struct row r = { 0 };
	pthread_t t;
	void *h;

	pthread_create(&t, NULL, named_thread, &fd);
	pthread_join(t, &h);
	CHECK(rows("buf_drm", (unsigned long)h, &r) == 1);
	CHECK(!strcmp(r.comm, "test_ledger"));	/* process, not thread */
	CHECK(!gem_close(fd, (unsigned long)h));
}

static int churn_dmabuf;

/*
 * Threads recycle each other's handles, with a different kind of buffer each
 * time; nothing may leak or vanish.
 */
static void *churn(void *arg)
{
	int i, fd = *(int *)arg;

	for (i = 0; i < 20000; i++) {
		struct drm_amdgpu_gem_userptr u = {
			.addr = 0x10000, .size = 4096,
		};
		unsigned int h;

		if (i % 2)
			h = gem_create(fd, 4096, AMDGPU_GEM_DOMAIN_GTT);
		else
			h = xioctl(fd, DRM_IOCTL_AMDGPU_GEM_USERPTR, &u) ?
				0 : u.handle;
		if (!h || gem_close(fd, h))
			return (void *)1;
		if (i % 4 == 0 && cs(fd, JOB_OK))
			return (void *)1;
	}
	return NULL;
}

/* One importer: two would share, and close, the same handle. */
static void *churn_import(void *arg)
{
	int i, fd = *(int *)arg;

	for (i = 0; i < 20000; i++) {
		struct drm_prime_handle p = { .fd = churn_dmabuf };

		if (xioctl(fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &p) ||
		    gem_close(fd, p.handle))
			return (void *)1;
	}
	return NULL;
}

static void test_churn(int fd)
{
	int other = open("/dev/dri/renderD128", O_RDWR);
	long long unknown = stat_of("unknown_frees");
	long long replaced = stat_of("replaced");
	struct drm_prime_handle p = { 0 };
	unsigned int keep[8];
	pthread_t t[8];
	void *bad;
	int i;

	for (i = 0; i < 8; i++)
		keep[i] = gem_create(fd, 4096, AMDGPU_GEM_DOMAIN_GTT);
	p.handle = gem_create(other, 4096, AMDGPU_GEM_DOMAIN_GTT);
	CHECK(!xioctl(other, DRM_IOCTL_PRIME_HANDLE_TO_FD, &p));
	churn_dmabuf = p.fd;
	for (i = 0; i < 8; i++)
		pthread_create(&t[i], NULL, i ? churn : churn_import, &fd);
	for (i = 0; i < 8; i++) {
		pthread_join(t[i], &bad);
		CHECK(!bad);
	}
	close(p.fd);
	close(other);
	usleep(500000);
	CHECK(rows("userptr", 0, NULL) == 0 && rows("import", 0, NULL) == 0);
	CHECK(stat_of("unknown_frees") == unknown);
	CHECK(stat_of("replaced") == replaced);
	printf("churn: left over %d buffers (want 8), %d jobs (want 0)\n",
	       rows("buf_drm", 0, NULL), rows("job", 0, NULL));
	CHECK(rows("buf_drm", 0, NULL) == 8);
	CHECK(rows("job", 0, NULL) == 0);
	for (i = 0; i < 8; i++)
		CHECK(!gem_close(fd, keep[i]));
	CHECK(rows("buf_drm", 0, NULL) == 0);
}

static volatile sig_atomic_t stop;

static void stop_traffic(int sig)
{
	stop = 1;
}

/*
 * Drive the render node without opening debugfs. A debugfs reader pins
 * the module and can make a concurrent rmmod fail with EAGAIN.
 */
static int traffic(int fd)
{
	struct sigaction action = { .sa_handler = stop_traffic, .sa_flags = SA_RESTART };
	unsigned long n = 0;

	sigemptyset(&action.sa_mask);
	if (sigaction(SIGTERM, &action, NULL))
		return 1;
	while (!stop) {
		unsigned int h = gem_create(fd, 4096, AMDGPU_GEM_DOMAIN_GTT);

		if (!h || gem_close(fd, h))
			return 1;
		if (++n == 1) {
			puts("traffic ready");
			fflush(stdout);
		}
		/* Leave time for the other virtual CPUs under software emulation. */
		if (n % 64 == 0)
			usleep(1000);
	}
	printf("traffic: %lu create/close pairs\n", n);
	return n == 0;
}

int main(int argc, char **argv)
{
	int fd;

	if (access("/sys/module/amdgpu_mock", F_OK) ||
	    !access("/sys/module/amdgpu", F_OK)) {
		fprintf(stderr, "run only in the mock-driver VM\n");
		return 1;
	}
	fd = open("/dev/dri/renderD128", O_RDWR);
	if (fd < 0) {
		perror("renderD128");
		return 1;
	}
	if (argc > 1 && !strcmp(argv[1], "traffic"))
		return traffic(fd);
	if (argc > 1 && !strcmp(argv[1], "faults"))
		return test_faults(fd);
	if (argc > 1 && !strcmp(argv[1], "reset-marker"))
		return cs(fd, RESET) != 0;
	if (argc > 1 && !strcmp(argv[1], "hold")) {
		if (!gem_create(fd, 64 << 20, AMDGPU_GEM_DOMAIN_VRAM) ||
		    !gem_create(fd, 16 << 20, AMDGPU_GEM_DOMAIN_GTT))
			return 1;
		puts("buffers ready");
		fflush(stdout);
		pause();
		return 0;
	}
	test_gem(fd);
	test_import(fd);
	test_va(fd);
	test_ctx(fd);
	test_jobs(fd);
	test_kfd();
	test_kfd_exit();
	test_close_drops_all();
	test_thread_name(fd);
	test_churn(fd);
	gem_create(fd, 1 << 20, AMDGPU_GEM_DOMAIN_VRAM);
	CHECK(!cs(fd, RESET));
	if (failures)
		printf("RESULT: %d checks failed\n", failures);
	else
		printf("RESULT: all checks passed\n");
	return failures != 0;
}
