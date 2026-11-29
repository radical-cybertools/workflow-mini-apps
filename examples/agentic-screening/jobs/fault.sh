#!/usr/bin/env bash
# The ladder's fault injection: pause one process of a running campaign for a while, then let it go
# on, to test that one slow node slows only its own share of the run (jobs/README.md, "Fault
# injection"). campaign.sh starts it in the background when AUTONMI_FAULT is set:
#
#   fault.sh RUN SPEC
#
# SPEC is KIND@AT+FOR or KIND@AT+FOR:NODE: AT seconds after Dragon starts, pause for FOR seconds the
# process KIND names on NODE, by default the job's last node (on two or more nodes, not the one that
# runs the mini-app and Dragon's global services). KIND is
#
#   manager    one of the store's managers on the node: the oldest process holding the first of the
#              store's pools there (each manager opens its own pool first; its clients open it later)
#   transport  the node's Dragon TCP transport agent (`dragon-tcp`), so the node's traffic to the
#              other nodes stops: a slow node
#
# It reaches the node with ssh (BatchMode), finds the process from /proc, by each process's stat and
# open files (never by its command line or environment), sends it SIGSTOP, again every 10 ms, and
# SIGCONT FOR seconds later, from a process on the node that outlives the ssh connection; it sends
# SIGCONT also when that process is ended early. Every step goes to RUN/fault.log, one line each,
# with the time, and every 10 s the share of the samples that found the process stopped.
# Without ssh between the job's nodes it logs that and does nothing. `fault.sh --find KIND`, run on
# a node during a run, prints the process it would pause, and pauses nothing.
set -u
me=${USER:-$(id -un)}

log() { echo "$(date +%s.%N) $(hostname -s) $*" >> "$logf"; }

# The process's start time, in clock ticks since boot: the 22nd field of /proc/<pid>/stat.
started() {
	local stat
	stat=$(cat "/proc/$1/stat" 2> /dev/null) || return 1
	set -- ${stat##*) }
	echo "${20}"
}

# The process's state, the 3rd field of /proc/<pid>/stat: T when stopped.
state() {
	local stat
	read -r stat < "/proc/$1/stat" 2> /dev/null || {
		echo gone
		return
	}
	set -- ${stat##*) }
	echo "$1"
}

# The open files of the process, one per line.
files() { timeout 5 find "/proc/$1/fd" -mindepth 1 -maxdepth 1 -printf '%l\n' 2> /dev/null; }

# The node's Dragon TCP transport agent: "pid what"
find_transport() {
	local pid
	pid=$(pgrep -u "$me" -x dragon-tcp | head -1)
	[ -n "$pid" ] && echo "$pid the node's TCP transport agent"
}

# One of the store's managers on this node: "pid what". The store's pools are this user's files in
# /dev/shm that are no node pool of Dragon's (def, inf, log): of the processes holding the first,
# Dragon's own (local services, which makes the pool, and the other dragon-* processes) left out,
# its manager is the oldest.
find_manager() {
	local pool pid best='' best_t='' t
	pool=$(find /dev/shm -maxdepth 1 -user "$me" -name 'DD*D' -printf '%f\n' 2> /dev/null |
		grep -Ev '(def|inf|log_)[0-9]*D$' | sort | head -1)
	[ -n "$pool" ] || return 1
	for pid in $(pgrep -u "$me"); do
		case $(cat "/proc/$pid/comm" 2> /dev/null) in dragon-*) continue ;; esac
		files "$pid" | grep -qx "/dev/shm/$pool" || continue
		t=$(started "$pid") || continue
		if [ -z "$best" ] || [ "$t" -lt "$best_t" ]; then
			best=$pid best_t=$t
		fi
	done
	[ -n "$best" ] && echo "$best a store manager, the owner of /dev/shm/$pool"
}

if [ "${1:-}" = --find ]; then # on a node, to check: fault.sh --find KIND prints what it would pause
	"find_${2:?manager or transport}"
	exit
fi
if [ "${1:-}" = --here ]; then # on the node: fault.sh --here KIND FOR LOG
	kind=$2 for=$3 logf=$4
	found=$("find_$kind") || {
		log "no $kind found here"
		exit 1
	}
	pid=${found%% *}
	trap 'kill -CONT "$pid" 2> /dev/null && log "SIGCONT $pid"' EXIT
	trap 'exit 0' HUP INT TERM
	kill -STOP "$pid" && log "SIGSTOP $pid ($kind) for $for s: ${found#* }"
	# Something in Dragon's processes sends them SIGCONT within about 0.2 s of a stop (a worker
	# stays stopped; a manager and the transport agent do not), so stop it again every 10 ms: it is
	# then stopped about 98 % of the time. Every 10 s, the share of samples that found it stopped.
	printf -v now '%(%s)T' -1
	end=$((now + for)) next=$((now + 10)) samples=0 stopped=0
	while [ "$now" -lt "$end" ]; do
		kill -STOP "$pid" 2> /dev/null || {
			log "$pid is gone"
			exit 1
		}
		sleep 0.01
		[ "$(state "$pid")" = T ] && stopped=$((stopped + 1))
		samples=$((samples + 1))
		printf -v now '%(%s)T' -1
		if [ "$now" -ge "$next" ] || [ "$now" -ge "$end" ]; then
			log "$pid stopped in $stopped of $samples samples"
			next=$((now + 10)) samples=0 stopped=0
		fi
	done
	exit 0
fi

run=${1:?run directory}
spec=${2:?KIND@AT+FOR[:NODE]}
logf=$run/fault.log
if ! [[ $spec =~ ^(manager|transport)@([0-9]+)\+([0-9]+)(:([A-Za-z0-9._-]+))?$ ]]; then
	log "AUTONMI_FAULT=$spec: not KIND@AT+FOR[:NODE] with KIND manager or transport; no fault"
	exit 2
fi
kind=${BASH_REMATCH[1]} at=${BASH_REMATCH[2]} for=${BASH_REMATCH[3]} node=${BASH_REMATCH[5]}
if [ -z "$node" ]; then
	node=$(scontrol show hostnames "${SLURM_JOB_NODELIST:-$(hostname -s)}" 2> /dev/null | tail -1)
	node=${node:-$(hostname -s)}
fi
# AT counts from Dragon's start, which campaign.sh marks in RUN/timeline
until start=$(awk '$1 == "dragon_start" {print $2}' "$run/timeline" 2> /dev/null) && [ -n "$start" ]; do
	sleep 1
done
wait_s=$(python3 -c "import sys, time; print(max(0.0, float(sys.argv[1]) + float(sys.argv[2]) - time.time()))" "$start" "$at")
log "$kind on $node at $at s for $for s (in $wait_s s)"
sleep "$wait_s"
here=$(readlink -f "$0")
if [ "$node" = "$(hostname -s)" ]; then
	setsid nohup "$here" --here "$kind" "$for" "$logf" < /dev/null > /dev/null 2>&1 &
elif ! timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$node" \
	"setsid nohup $(printf %q "$here") --here $kind $for $(printf %q "$logf") < /dev/null > /dev/null 2>&1 &"; then
	log "could not reach $node with ssh: no fault"
	exit 1
fi
