// SPDX-License-Identifier: MIT
/*
 * Cooperative replay in the mock guest only. The metadata comes from the
 * live ledger, but the client owns the checkpoint and performs every ioctl.
 * The mock backs the GEM object with shmem. No GPU executes this workload.
 */
#include <err.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <linux/dma-buf.h>
#include "mock/client.h"

#define REQUIRE(expr) do { if (!(expr)) errx(1, "line %d: %s", __LINE__, #expr); } while (0)
#define MAX_BYTES (1U << 20)

enum object { GEM, MAP, CTX, KFD, QUEUE, NOBJ };
enum mode { RESTORE, EMPTY, CORRUPT, ALLOC_FAIL };
static const char *kinds[] = { "buf_drm", "map", "ctx", "buf_kfd", "queue" };
static const char *modes[] = { "restore", "empty", "corrupt", "alloc_fail" };

struct graph {
	int drm, kfd, prime;
	unsigned int gem, ctx, queue;
	unsigned long long memory;
	uint32_t *words;
	size_t size;
};

static unsigned long long now_ns(void)
{
	struct timespec ts;

	if (clock_gettime(CLOCK_MONOTONIC, &ts))
		err(1, "clock");
	return ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

/* The client is quiescent and owns exactly one of each supported kind.
 * Reject an unexpected or incomplete graph instead of guessing its edges.
 */
static void snapshot(struct row *plan, int expected)
{
	char line[512], kind[32];
	FILE *f = fopen(DIR "objects", "r");
	struct row r;
	int i, owner;
	unsigned int seen = 0;

	REQUIRE(f && fgets(line, sizeof(line), f));
	while (fgets(line, sizeof(line), f)) {
		REQUIRE(parse_row(line, kind, &owner, &r));
		if (owner != getpid())
			continue;
		for (i = 0; i < NOBJ; i++)
			if (!strcmp(kinds[i], kind))
				break;
		REQUIRE(plan && i < NOBJ && !(seen & (1U << i)) && r.generation);
		seen |= 1U << i;
		plan[i] = r;
	}
	REQUIRE(!ferror(f) && !fclose(f));
	REQUIRE(seen == (1U << expected) - 1);
	if (!expected)
		return;
	REQUIRE(plan[GEM].a <= MAX_BYTES && plan[GEM].a == plan[MAP].a);
	REQUIRE(plan[MAP].b == plan[GEM].key && plan[MAP].d == 0);
	if (expected == 3)
		return;
	REQUIRE(plan[KFD].c == plan[QUEUE].c && plan[KFD].d == plan[QUEUE].d);
	REQUIRE(plan[QUEUE].b <= plan[KFD].a);
}

static void verify(const struct graph *g, const struct row *spec,
		   const struct row *live)
{
	int i;

	REQUIRE(live[GEM].key == g->gem && live[MAP].key == spec[MAP].key);
	REQUIRE(live[CTX].key == g->ctx && live[KFD].key == g->memory);
	REQUIRE(live[QUEUE].key == g->queue);
	for (i = 0; i < NOBJ; i++) {
		REQUIRE(live[i].a == spec[i].a && live[i].c == spec[i].c);
		REQUIRE(live[i].b == (i == MAP ? g->gem : spec[i].b));
		REQUIRE(live[i].d == spec[i].d);
		if (spec[i].generation) {
			REQUIRE(live[i].generation > spec[i].generation);
			if (i != MAP)
				REQUIRE(live[i].key != spec[i].key);
		}
	}
}

static int build(struct graph *g, const struct row *p, int replay, int fail)
{
	union drm_amdgpu_ctx c = { .in = {
		.op = AMDGPU_CTX_OP_ALLOC_CTX, .priority = (int)p[CTX].a,
		.flags = p[CTX].b,
	} };
	union drm_amdgpu_gem_create b = { .in = {
		.bo_size = p[GEM].a, .domains = p[GEM].b, .domain_flags = p[GEM].c,
	} };
	struct drm_amdgpu_gem_va v = {
		.operation = AMDGPU_VA_OP_MAP, .va_address = p[MAP].key,
		.map_size = p[MAP].a, .flags = p[MAP].c, .offset_in_bo = p[MAP].d,
	};
	struct kfd_ioctl_alloc_memory_of_gpu_args m = {
		.size = fail ? 0 : p[KFD].a, .flags = p[KFD].b,
		.va_addr = p[KFD].c, .gpu_id = p[KFD].d,
	};
	struct kfd_ioctl_create_queue_args q = {
		.queue_type = p[QUEUE].a, .ring_size = p[QUEUE].b,
		.ring_base_address = p[QUEUE].c, .gpu_id = p[QUEUE].d,
	};
	struct drm_prime_handle prime = { .flags = DRM_CLOEXEC | DRM_RDWR };
	unsigned int pad = 0;
	int ret;

	*g = (struct graph){ .prime = -1, .size = p[GEM].a };
	g->drm = open("/dev/dri/renderD128", O_RDWR);
	g->kfd = open("/dev/kfd", O_RDWR);
	REQUIRE(g->drm >= 0 && g->kfd >= 0);
	REQUIRE(!xioctl(g->drm, DRM_IOCTL_AMDGPU_CTX, &c));
	g->ctx = c.out.alloc.ctx_id;
	/* Occupy the old GEM number to force the map to use a new handle. */
	if (replay) {
		pad = gem_create(g->drm, 4096, AMDGPU_GEM_DOMAIN_GTT);
		REQUIRE(pad && pad == p[GEM].key);
	}
	REQUIRE(!xioctl(g->drm, DRM_IOCTL_AMDGPU_GEM_CREATE, &b));
	prime.handle = v.handle = g->gem = b.out.handle;
	if (pad)
		REQUIRE(!gem_close(g->drm, pad));
	REQUIRE(!xioctl(g->drm, DRM_IOCTL_AMDGPU_GEM_VA, &v));
	ret = xioctl(g->kfd, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &m);
	if (ret)
		return ret;
	g->memory = m.handle;
	REQUIRE(!xioctl(g->kfd, AMDKFD_IOC_CREATE_QUEUE, &q));
	g->queue = q.queue_id;
	REQUIRE(!xioctl(g->drm, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime));
	g->prime = prime.fd;
	g->words = mmap(NULL, g->size, PROT_READ | PROT_WRITE, MAP_SHARED, g->prime, 0);
	if (g->words == MAP_FAILED)
		err(1, "map dma-buf");
	return 0;
}

static void discard(struct graph *g)
{
	struct kfd_ioctl_destroy_queue_args q = { .queue_id = g->queue };
	struct kfd_ioctl_free_memory_of_gpu_args m = { .handle = g->memory };

	if (g->queue)
		REQUIRE(!xioctl(g->kfd, AMDKFD_IOC_DESTROY_QUEUE, &q));
	if (g->memory)
		REQUIRE(!xioctl(g->kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &m));
	if (g->prime >= 0) {
		REQUIRE(!munmap(g->words, g->size));
		REQUIRE(!close(g->prime));
	}
	/* Last DRM close retires the context, mapping and GEM handle. */
	REQUIRE(!close(g->drm) && !close(g->kfd));
	snapshot(NULL, 0);
}

static void sync_access(const struct graph *g, unsigned long long phase)
{
	struct dma_buf_sync s = { .flags = phase | DMA_BUF_SYNC_RW };
	int ret;

	do {
		ret = xioctl(g->prime, DMA_BUF_IOCTL_SYNC, &s);
	} while (ret == -EINTR || ret == -EAGAIN);
	REQUIRE(!ret);
}

/* A deterministic CPU workload on real shared pages in the guest. */
static void advance(uint32_t *words, size_t size, unsigned int first, unsigned int end)
{
	for (unsigned int step = first; step < end; step++)
		for (size_t i = 0; i < size / sizeof(*words); i++)
			words[i] = words[i] * 1664525U + 1013904223U + step + i;
}

static void trial(unsigned int id, unsigned int size, enum mode mode)
{
	static uint32_t checkpoint[MAX_BYTES / 4], control[MAX_BYTES / 4];
	const struct row spec[NOBJ] = {
		[GEM] = { .a = size, .b = AMDGPU_GEM_DOMAIN_VRAM },
		[MAP] = { .key = 0x200000, .a = size },
		[CTX] = { .a = -512LL },
		[KFD] = { .a = 65536, .b = KFD_IOC_ALLOC_MEM_FLAGS_GTT,
			  .c = 0x7f0000000000ULL, .d = 1234 },
		[QUEUE] = { .a = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL, .b = 4096,
			    .c = 0x7f0000000000ULL, .d = 1234 },
	};
	struct row saved[NOBJ], rebuilt[NOBJ];
	struct graph g;
	unsigned long long start, checkpoint_ns, begin, build_ns, ready_ns = 0;
	unsigned int verified = 0;
	int ret;

	REQUIRE(!build(&g, spec, 0, 0));
	sync_access(&g, DMA_BUF_SYNC_START);
	memset(g.words, id, size);
	advance(g.words, size, 0, 3);
	start = now_ns();
	memcpy(checkpoint, g.words, size);
	checkpoint_ns = now_ns() - start;
	sync_access(&g, DMA_BUF_SYNC_END);
	snapshot(saved, NOBJ);
	verify(&g, spec, saved);
	memset(control, id, size);
	advance(control, size, 0, 6);

	begin = now_ns();
	REQUIRE(!cs(g.drm, RESET));   /* notification only */
	discard(&g);                 /* the client deliberately drops its state */
	start = now_ns();
	ret = build(&g, saved, 1, mode == ALLOC_FAIL);
	build_ns = now_ns() - start;
	if (mode == ALLOC_FAIL) {
		REQUIRE(ret == -EINVAL);
		snapshot(rebuilt, 3); /* GEM, map and context only */
	} else {
		REQUIRE(!ret);
		snapshot(rebuilt, NOBJ);
		verify(&g, saved, rebuilt);
		sync_access(&g, DMA_BUF_SYNC_START);
		if (mode != EMPTY)
			memcpy(g.words, checkpoint, size);
		if (mode == CORRUPT)
			g.words[size / 8] ^= 1;
		if (!memcmp(checkpoint, g.words, size)) {
			REQUIRE(mode == RESTORE);
			ready_ns = now_ns() - begin;
			advance(g.words, size, 3, 6);
			REQUIRE(!memcmp(control, g.words, size));
			verified = size;
		} else {
			REQUIRE(mode == EMPTY || mode == CORRUPT);
		}
		sync_access(&g, DMA_BUF_SYNC_END);
	}
	discard(&g);
	printf("%u\t%s\t%u\t%llu\t%llu\t%llu\t%u\n",
	       id, modes[mode], size, checkpoint_ns, build_ns, ready_ns, verified);
}

int main(void)
{
	static const enum mode cycle[] = {
		RESTORE, RESTORE, RESTORE, RESTORE, RESTORE, RESTORE, RESTORE, RESTORE,
		EMPTY, CORRUPT, ALLOC_FAIL,
	};
	unsigned int i, n = 0;

	if (!mock_only())
		return 1;
	puts("trial\tmode\tbytes\tcheckpoint_ns\tbuild_ns\tready_ns\tverified_bytes");
	for (i = 0; i < 2 * sizeof(cycle) / sizeof(cycle[0]); i++) {
		enum mode mode = cycle[i % (sizeof(cycle) / sizeof(cycle[0]))];

		trial(++n, 65536, mode);
		trial(++n, MAX_BYTES, mode);
	}
	return 0;
}
