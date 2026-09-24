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
