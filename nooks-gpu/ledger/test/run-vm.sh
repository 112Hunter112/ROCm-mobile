#!/usr/bin/env bash
# Test nooks_ledger in a throwaway QEMU VM; touches nothing on the host.
#   run-vm.sh KDIR VMLINUZ MODULES_DIR BUSYBOX
# KDIR        kernel headers to build against
# MODULES_DIR the matching /lib/modules/<version>
# Needs gcc, make, qemu-system-x86_64, zstd, depmod, cpio or busybox.
# Set QEMU to use another binary, QEMU_ARGS for extra options.
set -euo pipefail
[ $# = 4 ] || { sed -n '2,8p' "$0"; exit 2; }
KDIR=$1 VMLINUZ=$2 MODDIR=$3 BB=$4
HERE=$(cd "$(dirname "$0")" && pwd)
V=$(basename "$MODDIR")
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
R=$W/root; mkdir -p "$W/ledger" "$W/mock" "$R"/{bin,dev,proc,sys,t} "$R/lib/modules/$V"

cp "$HERE"/../nooks_ledger.c "$HERE"/../Makefile "$W/ledger"
cp "$HERE"/mock/{amdgpu_mock.c,Makefile} "$W/mock"
for m in ledger mock; do
	make -s -C "$KDIR" M="$W/$m" W=1 modules >"$W/log" 2>&1 || { cat "$W/log"; exit 1; }
	grep -E 'warning: (unused|.*\[-W)|error' "$W/log" || true
done
gcc -O2 -Wall -static -pthread -o "$R/t/test_ledger" "$HERE/test_ledger.c"
cp "$W/ledger/nooks_ledger.ko" "$W/mock/amdgpu_mock.ko" "$R/t"
[ -z "${NOOKSCTL:-}" ] || cp "$NOOKSCTL" "$R/t/nooksctl"

# Copy amdgpu and everything it and the mock depend on.
need() {
	grep -E "/($1)\.ko[^:]*:" "$MODDIR/modules.dep" | tr -d : | tr ' ' '\n'
}
if [ ! -f "$MODDIR/modules.dep" ]; then
	depmod -b "${MODDIR%/lib/modules/*}" "$V"
fi
need 'amdgpu|gpu-sched|drm_shmem_helper' | sort -u | while read -r m; do
	[ -n "$m" ] || continue
	mkdir -p "$R/lib/modules/$V/$(dirname "$m")"
	case $m in
	*.zst) zstd -dqf "$MODDIR/$m" -o "$R/lib/modules/$V/${m%.zst}" ;;
	*) cp "$MODDIR/$m" "$R/lib/modules/$V/$m" ;;
	esac
done
cp "$MODDIR"/modules.{builtin,order} "$R/lib/modules/$V/" 2>/dev/null || true
depmod -b "$R" "$V" 2>/dev/null

cp "$BB" "$R/bin/busybox"
cat >"$R/init" <<'I'
#!/bin/busybox sh
/bin/busybox --install -s /bin
mount -t proc p /proc; mount -t sysfs s /sys; mount -t devtmpfs d /dev
mount -t debugfs g /sys/kernel/debug
D=/sys/kernel/debug/nooks_ledger
echo "== $(uname -r)"
echo "== no driver loaded"
insmod /t/nooks_ledger.ko && { grep -c ' yes ' $D/stats; rmmod nooks_ledger; }
echo "== real amdgpu (no GPU present)"
modprobe amdgpu && insmod /t/nooks_ledger.ko && cat $D/stats
rmmod nooks_ledger && rmmod amdgpu || echo "RESULT: unload failed"
echo "== mock"
modprobe gpu-sched; modprobe drm_shmem_helper
insmod /t/amdgpu_mock.ko && insmod /t/nooks_ledger.ko
/t/test_ledger
cat $D/stats $D/resets
if [ -x /t/nooksctl ]; then
	cat $D/objects >/t/before
	/t/test_ledger hold & sleep 1
	cat $D/objects >/t/after
	cat $D/summary; /t/nooksctl summary; /t/nooksctl check
	/t/nooksctl diff /t/before /t/after
	kill $!; wait
fi
for i in 1 2 3 4 5; do
	/t/test_ledger >/dev/null 2>&1 &
	sleep 0.3; rmmod nooks_ledger; insmod /t/nooks_ledger.ko; wait
done
rmmod nooks_ledger && rmmod amdgpu_mock && echo "== reload under load: ok"
echo "== kernel complaints"
dmesg | grep -E 'BUG|WARNING|Oops|RIP:|Call Trace|stall|unchecked|nooks_ledger' | grep -v 'loading out-of-tree\|verification failed'
echo "== end"
poweroff -f
I
chmod +x "$R/init"
(cd "$R" && find . | if command -v cpio >/dev/null; then cpio -oH newc; else "$BB" cpio -oH newc; fi) 2>/dev/null | gzip -1 >"$W/initrd"

timeout "${VM_TIMEOUT:-240}" "${QEMU:-qemu-system-x86_64}" ${QEMU_ARGS:-} \
	-accel kvm -accel tcg -cpu max -smp 4 -m 2048 -nographic -no-reboot -net none \
	-kernel "$VMLINUZ" -initrd "$W/initrd" \
	-append "console=ttyS0 quiet panic=-1 oops=panic loglevel=3" | tr -d '\r' | tee "$W/out"
grep -q 'RESULT: all checks passed' "$W/out" && grep -q '^== end' "$W/out"
