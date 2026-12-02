#!/bin/sh
# Re-run the failing tile-policy probe compile from pytest-C.log line 134 without the launcher, then with it.
R=/inspire/hdd/global_user/czxs25220150/projects/GenerativeQC/dft-t1x-20261201
O=$R/runs/ab3461-tests2
line=$(sed -n 134p $O/pytest-C.log)
"$R/../h100-portability/20261027-fd06/env/bin/python" -I - "$line" > $O/probe-cmd.txt <<'PY'
import ast, sys
s = sys.argv[1]
cmd = ast.literal_eval(s[s.index("Command '") + 9: s.index("' returned")])
print("\n".join(cmd))
PY
set --
while IFS= read -r a; do set -- "$@" "$a"; done < $O/probe-cmd.txt
ls -la "$(echo "$@" | tr ' ' '\n' | grep 'tiles.cpp$')" > $O/probe.txt 2>&1
shift
"$@" -o /tmp/probe-direct.o >> $O/probe.txt 2>&1; echo "direct exit $?" >> $O/probe.txt
set --
while IFS= read -r a; do set -- "$@" "$a"; done < $O/probe-cmd.txt
export SCCACHE_DIR=$O/sccache-probe SCCACHE_SERVER_UDS=$O/sccache-probe.sock SCCACHE_IDLE_TIMEOUT=60
"$@" -o /tmp/probe-sccache.o >> $O/probe.txt 2>&1; echo "sccache exit $?" >> $O/probe.txt
export SCCACHE_SERVER_UDS=/tmp/sccache-probe.sock
"$@" -o /tmp/probe-sccache2.o >> $O/probe.txt 2>&1; echo "sccache /tmp-uds exit $?" >> $O/probe.txt
"$1" --show-stats 2>&1 | head -5 >> $O/probe.txt
