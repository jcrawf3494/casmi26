# [cell 02a] Register MassSpecGym in the in-session asset registry (rules.md §5.7).
#
# My omission, not a problem with your run: exp_055's CONFIG names `massspecgym` as an external
# asset, and `check_external_policy` requires every named asset to appear in
# `external_pool.REGISTERED_ASSETS`, which mirrors the PROJECT_STATE §7 licensing register. The §7
# register row for MassSpecGym has existed since 2026-10-11 and the host cleared it by name
# (ruling 742991), so the gate is right to insist and the register entry is the thing that was
# already in place -- I simply never added the mirror line in code.
#
# INSERT THIS CELL ABOVE cell 02 and run it, then run cell 02 again and carry on. Re-running
# cell 02 is safe: the Drive mount and the pip install are both no-ops the second time, and the
# run folder is minute-stamped so it just gets a fresh one.
from casmi import external_pool as xp

xp.REGISTERED_ASSETS['massspecgym'] = (
    'MassSpecGym, MIT (code; HF dataset card read 2026-10-11), host-cleared by name (742991); '
    'aggregate licence governs per rules.md §5.3; register row PROJECT_STATE §7')
print('registered external assets:', sorted(xp.REGISTERED_ASSETS))
print('[cell 02a done] now re-run cell 02')
