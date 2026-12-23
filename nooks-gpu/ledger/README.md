# nooks_ledger: one record per live GPU object

`nooks_gpu` counts events. `nooks_ledger` keeps a record for every live buffer,
mapping, context, queue and in-flight job, with the arguments that created it.
That is the state a replay-based recovery would have to rebuild.

It needs no kernel patches. Hooks whose symbol is missing are logged and
skipped.

## Build and load

    make
    sudo kmodsign sha512 /var/lib/shim-signed/mok/MOK.priv \
        /var/lib/shim-signed/mok/MOK.der nooks_ledger.ko    # Secure Boot only
    sudo insmod nooks_ledger.ko
    sudo rmmod nooks_ledger

Files in `/sys/kernel/debug/nooks_ledger/` (root only):

| File | Contents |
|---|---|
| `summary` | Objects and memory per process |
| `objects` | Every record, tab separated; field meanings are in `struct nl_obj` |
| `resets` | The last 32 GPU resets and how much state was live at each |
| `stats` | Hook hits and misses, and job outcomes |

Save an object snapshot with
`sudo cat /sys/kernel/debug/nooks_ledger/objects > before.tsv`. It can contain
process names and addresses. Keep raw captures private.

Use [`nooksctl`](../nooksctl/) to summarize a snapshot, compare two files,
or check live VRAM totals against the kernel's DRM and KFD accounting.

## Test without a GPU

`test/run-vm.sh` boots a throwaway QEMU VM. It loads the module with no GPU
driver, with the real `amdgpu`, and with `test/mock`, a small driver that uses
amdgpu's function names and ioctls. `test/test_ledger.c` then checks every kind
of record. Run the script without arguments for usage. Keep the mock driver in
the guest. It registers the same device names as the real driver.

## Known limits

- State created before the module loads is invisible. `unknown_frees` in
  `stats` counts frees of objects it never saw.
- Load it after `amdgpu`. If `amdgpu` is reloaded, reload this module too;
  `stats` shows dead hooks as `GONE`.
- A nonzero `nmissed` on an ioctl hook means records are missing or stale, so
  discard that run.
- Imported buffers have no size, because the import ioctl does not report one.
- GEM handle renames (`DRM_IOCTL_GEM_CHANGE_HANDLE`, kernel 7.0) and KFD state
  created by SVM or CRIU restore are not recorded.
- Mapping and clearing the same GPU address range from two threads at once can
  leave a stale mapping record.
- `drm_dev_wedged_event` does not exist on 6.8, so single-ring resets are not
  recorded there.
