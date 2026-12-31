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
R=$W/root; mkdir -p "$W"/{ledger,mock,events} "$R"/{bin,dev,proc,sys,t} "$R/lib/modules/$V"

cp "$HERE"/../../{nooks_gpu.c,Makefile} "$W/events"
cp "$HERE"/../nooks_ledger.c "$HERE"/../Makefile "$W/ledger"
cp "$HERE"/mock/{amdgpu_mock.c,Makefile} "$W/mock"
for m in events ledger mock; do
	make -s -C "$KDIR" M="$W/$m" W=1 modules >"$W/log" 2>&1 || { cat "$W/log"; exit 1; }
	if grep -E 'warning: (unused|.*\[-W)|error:' "$W/log"; then exit 1; fi
done
gcc -O2 -Wall -Werror -static -pthread -o "$R/t/test_ledger" "$HERE/test_ledger.c"
gcc -O2 -Wall -Wextra -Werror -static -o "$R/t/recovery" "$HERE/recovery.c"
cp "$W/events/nooks_gpu.ko" "$W/ledger/nooks_ledger.ko" "$W/mock/amdgpu_mock.ko" "$R/t"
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
set -eu
trap 'echo "RESULT: guest failed"; poweroff -f' EXIT
mount -t proc p /proc; mount -t sysfs s /sys; mount -t devtmpfs d /dev
mount -t debugfs g /sys/kernel/debug
D=/sys/kernel/debug/nooks_ledger
E=/sys/kernel/debug/nooks_gpu
ready() {
	i=0
	until grep -q "${3:-ready}" "$1"; do
		kill -0 "$2"
		i=$((i+1))
		[ "$i" -lt 100 ] || exit 1
		sleep 0.1
	done
}
echo "== $(uname -r)"
echo "== no driver loaded"
insmod /t/nooks_ledger.ko
grep -c ' yes ' $D/stats
rmmod nooks_ledger
echo "== real amdgpu (no GPU present)"
modprobe amdgpu
for profile in generic i915 xe amdgpu; do
	insmod /t/nooks_gpu.ko profile="$profile"
	grep -qx "profile: $profile" "$E/probes"
	grep -q '^drm_gem_close_ioctl .*attached' "$E/probes"
	if [ "$profile" = amdgpu ]; then
		grep -q '^amdgpu_gem_create_ioctl .*attached (ret)' "$E/probes"
	fi
	rmmod nooks_gpu
	echo "event profile $profile: ok"
done
insmod /t/nooks_ledger.ko
cat $D/stats
grep -q '^amdgpu_gem_create_ioctl .*yes ' $D/stats
rmmod nooks_ledger
rmmod amdgpu
echo "== mock"
modprobe gpu-sched; modprobe drm_shmem_helper
insmod /t/amdgpu_mock.ko
if insmod /t/nooks_gpu.ko max_processes=0 2>/dev/null; then exit 1; fi
insmod /t/nooks_gpu.ko max_processes=1
/t/test_ledger counters
cat "$E/processes"
# Two GEM calls, one success, one failure, one close. The second process
# cannot allocate a row and must increment the dropped event counter.
awk '$2 == "test_ledger" && $3 == "no" && $5 == 0 && $7 == 2 && $8 == 1 && $9 == 1 && $10 == 1 {ok=1} END {exit !ok}' "$E/processes"
grep -qx 'dropped_events: 0' "$E/stats"
/t/test_ledger counters
cat "$E/stats"
grep -qx 'processes_tracked: 1' "$E/stats"
grep -qx 'dropped_events: 5' "$E/stats"
grep -qx 'total_events: 5' "$E/stats"
grep -qx 'total_resets: 2' "$E/resets"
rmmod nooks_gpu
echo "event accounting: ok"
insmod /t/nooks_ledger.ko
/t/test_ledger
cat $D/stats $D/resets
grep -q '^objects=0 dropped=0 replaced=0 unknown_frees=0$' $D/stats
grep -q 'device.*test_ledger' $D/resets
if [ -x /t/nooksctl ]; then
	cat $D/objects >/t/before
	/t/test_ledger hold >/t/hold.log & holder=$!
	ready /t/hold.log "$holder"
	cat $D/objects >/t/after
	cat $D/summary
	/t/nooksctl summary >/t/summary
	cat /t/summary
	grep -Eq '64\.0 +16\.0 +test_ledger +buf_drm=2' /t/summary
	/t/nooksctl check
	/t/nooksctl diff /t/before /t/after >/t/diff
	cat /t/diff
	grep -qx '2 created, 0 gone, 2 live' /t/diff
	# A mock notification while the holder is alive, followed by an
	# explicit process exit. The driver has not reset a physical GPU.
	/t/nooksctl record /t/window.nooks 3 1500 >/t/record.log & recorder=$!
	ready /t/record.log "$recorder" 'sample 1/3'
	/t/test_ledger reset-marker
	kill "$holder"
	wait "$holder" || [ "$?" = 143 ]
	wait "$recorder"
	[ "$(stat -c %a /t/window.nooks)" = 600 ]
	echo "== capture begin"
	cat /t/window.nooks
	echo "== capture end"
	/t/nooksctl report /t/window.nooks >/t/report
	cat /t/report
	grep -q 'peak_objects=2 reset_records=1' /t/report
	awk -v pid="$holder" '$1 == pid && $2 == 2 && $3 == 0 && $4 == 2 && $5 == 0 && $6 == 67108864 {ok=1} END {exit !ok}' /t/report
fi
echo "== controlled scheduler faults"
/t/test_ledger faults
cat $D/stats
grep -q '^objects=0 dropped=0 replaced=0 unknown_frees=0$' $D/stats
awk '$2 == "yes" && $4 != 0 {exit 1}' $D/stats
echo "== recovery begin"
/t/recovery
echo "== recovery end"
cat $D/stats
grep -q '^objects=0 dropped=0 replaced=0 unknown_frees=0$' $D/stats
awk '$2 == "yes" && $4 != 0 {exit 1}' $D/stats
/t/test_ledger traffic >/t/traffic.log & client=$!
ready /t/traffic.log "$client"
for i in 1 2 3 4 5; do
	rmmod nooks_ledger
	[ ! -e "$D" ]
	insmod /t/nooks_ledger.ko
	sleep 0.3
	kill -0 "$client"
	awk '$1 == "amdgpu_gem_create_ioctl" && $3 > 0 { ok=1 } END { exit !ok }' "$D/stats"
	echo "reload $i: ok"
done
kill "$client"
wait "$client"
cat /t/traffic.log
rmmod nooks_ledger
rmmod amdgpu_mock
echo "== reload under load: ok"
echo "== kernel complaints"
dmesg | grep -E 'BUG|WARNING|Oops|RIP:|Call Trace|stall|unchecked|nooks_ledger' | grep -v 'loading out-of-tree\|verification failed'
echo "== end"
trap - EXIT
poweroff -f
I
chmod +x "$R/init"
(cd "$R" && find . | if command -v cpio >/dev/null; then cpio -oH newc; else "$BB" cpio -oH newc; fi) 2>/dev/null | gzip -1 >"$W/initrd"

accel=(-accel tcg)
if [[ -r /dev/kvm && -w /dev/kvm ]]; then accel=(-accel kvm -accel tcg); fi
timeout "${VM_TIMEOUT:-480}" "${QEMU:-qemu-system-x86_64}" ${QEMU_ARGS:-} \
	"${accel[@]}" -cpu max -smp 4 -m 2048 -nographic -no-reboot -net none \
	-kernel "$VMLINUZ" -initrd "$W/initrd" \
	-append "console=ttyS0 quiet panic=-1 oops=panic loglevel=3" | stdbuf -oL tr -d '\r' | tee "$W/out"
grep -qx 'RESULT: all checks passed' "$W/out"
grep -qx 'event accounting: ok' "$W/out"
grep -qx 'fault reset window: 32/32 markers verified' "$W/out"
grep -qx '== recovery end' "$W/out"
awk '$2 == "restore" && $3 == $7 && $6 > 0 {ok++}
     ($2 == "corrupt" || $2 == "empty" || $2 == "alloc_fail") && $6 == 0 && $7 == 0 {rejected++}
     END {exit !(ok == 32 && rejected == 12)}' "$W/out"
grep -qx '== reload under load: ok' "$W/out"
grep -qx '== end' "$W/out"
if grep -Eq 'RESULT: guest failed|BUG:|WARNING: CPU:|Oops:|Kernel panic|Call Trace:|soft lockup|general protection fault' "$W/out"; then
	exit 1
fi
