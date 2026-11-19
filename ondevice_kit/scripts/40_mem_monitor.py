"""메모리·온도 감시 (측정 지표 '메모리': 프로세스별 VmHWM, cgroup memory.peak, 주요 페이지 폴트. 온도·스로틀링을 같은 시간축에).

- 대상: --match llama-server,41_det_bench (명령줄에 그 문자열이 든 프로세스, 나중에 뜬 것도 잡는다) 또는 --pids 1234,5678
- 주기마다 /proc/<pid>/status(VmRSS·VmHWM·RssAnon·RssFile·VmSwap), cgroup v2(memory.current·memory.peak·memory.stat),
  /proc/meminfo(MemAvailable·SwapTotal·SwapFree), /proc/vmstat(pgmajfault)를 읽어 jsonl 한 줄로 쓴다.
  vcgencmd 가 있으면(Pi) --temp-every 초마다 온도·스로틀링도 쓴다.
- 최댓값은 샘플이 아니라 커널 기록(VmHWM, memory.peak)을 쓴다. 샘플 사이에 잠깐 튄 값도 놓치지 않는다.
  두 프로세스 합계는 cgroup memory.peak 가 기준이고, cgroup 이 없으면 샘플마다 VmRSS 합의 최댓값으로 대신한다.
- --cgroup self 면 이 프로세스가 속한 cgroup 을 쓴다(43_pi_baseline.sh 가 단계마다 systemd-run 범위를 따로 만든다).
  cgroup 을 주면 --match 로 찾은 프로세스 중 그 cgroup 안에 있는 것만 센다(같은 이름의 다른 프로세스를 빼려고).
- 끝(Ctrl-C·SIGTERM, --duration, --stop-when-gone)에 <out>.summary.json 을 쓴다.

사용: python scripts/40_mem_monitor.py --match llama-server,41_det_bench --cgroup self --hz 10 --out logs/mem.jsonl
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import time

KB_KEYS = ('VmRSS', 'VmHWM', 'RssAnon', 'RssFile', 'VmSwap')


def read_kv(path, keys=None):
    out = {}
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(':') if ':' in line else line.partition(' ')
                k = k.strip()
                if keys is None or k in keys:
                    m = re.match(r'\s*(\d+)', v)
                    if m:
                        out[k] = int(m.group(1))
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    return out


def cmdline(pid):
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return f.read().replace(b'\0', b' ').decode(errors='replace').strip()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return ''


def find_pids(patterns):
    me = os.getpid()
    out = {}
    for d in os.listdir('/proc'):
        if d.isdigit() and int(d) != me:
            c = cmdline(d)
            if c and any(p in c for p in patterns):
                out[int(d)] = c
    return out


def cgroup_dir(arg):
    if not arg:
        return None
    if arg == 'self':
        with open('/proc/self/cgroup') as f:
            rel = f.read().strip().split('::', 1)[-1]
        arg = '/sys/fs/cgroup' + rel
    return arg if os.path.isdir(arg) else None


def cgroup_pids(cg):
    try:
        return {int(x) for x in open(os.path.join(cg, 'cgroup.procs')).read().split()}
    except (FileNotFoundError, PermissionError):
        return None


def read_cgroup(cg):
    if cg is None:
        return None
    out = {}
    for k in ('memory.current', 'memory.peak'):
        try:
            out[k] = int(open(os.path.join(cg, k)).read().split()[0])
        except (FileNotFoundError, ValueError, PermissionError):
            pass
    st = read_kv(os.path.join(cg, 'memory.stat'), {'anon', 'file'})
    if st:
        out.update({f'stat.{k}': v for k, v in st.items()})
    return out


def vcgencmd():
    if not shutil.which('vcgencmd'):
        return None
    out = {}
    try:
        t = subprocess.run(['vcgencmd', 'measure_temp'], capture_output=True, text=True, timeout=2).stdout
        out['temp_c'] = float(re.search(r'([\d.]+)', t).group(1))
        th = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=2).stdout
        out['throttled'] = th.strip().split('=')[-1]
    except Exception:  # noqa: BLE001  측정을 멈추지 않는다
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='', help='쉼표로 구분한 명령줄 부분 문자열')
    ap.add_argument('--pids', default='')
    ap.add_argument('--cgroup', default='', help="cgroup v2 경로 또는 self")
    ap.add_argument('--hz', type=float, default=10.0)
    ap.add_argument('--temp-every', type=float, default=1.0, help='vcgencmd 호출 간격(초)')
    ap.add_argument('--duration', type=float, default=0, help='0 이면 신호를 받을 때까지')
    ap.add_argument('--stop-when-gone', action='store_true', help='잡았던 대상이 모두 끝나면 멈춘다')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    pats = [p for p in a.match.split(',') if p]
    fixed = {int(p): cmdline(p) for p in a.pids.split(',') if p}
    cg = cgroup_dir(a.cgroup)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    stop = {'flag': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    seen, peak, n, sum_rss_max, avail_min, swap_used_max, temp_max, throttled = {}, {}, 0, 0, None, 0, None, set()
    vm0 = (read_kv('/proc/vmstat', {'pgmajfault'}) or {}).get('pgmajfault', 0)
    t0 = last_temp = time.time()
    with open(a.out, 'w') as fo:
        try:
            while not stop['flag']:
                now = time.time()
                targets = dict(fixed)
                if pats:
                    targets.update(find_pids(pats))
                    inside = cgroup_pids(cg) if cg else None
                    if inside is not None:
                        targets = {p: c for p, c in targets.items() if p in inside or p in fixed}
                rec = dict(t=round(now - t0, 3), procs={})
                sum_rss = 0
                for pid, c in targets.items():
                    st = read_kv(f'/proc/{pid}/status', KB_KEYS)
                    if not st:
                        continue
                    seen.setdefault(pid, c[:160])
                    rec['procs'][pid] = {k: round(v / 1024, 1) for k, v in st.items()}          # MB
                    p = peak.setdefault(pid, {})
                    for k, v in rec['procs'][pid].items():
                        p[k] = max(p.get(k, 0), v)
                    sum_rss += rec['procs'][pid].get('VmRSS', 0)
                sum_rss_max = max(sum_rss_max, sum_rss)
                cgv = read_cgroup(cg)
                if cgv:
                    rec['cgroup_mb'] = {k: round(v / 2 ** 20, 1) for k, v in cgv.items()}
                mi = read_kv('/proc/meminfo', {'MemAvailable', 'SwapTotal', 'SwapFree'}) or {}
                rec['mem_mb'] = {k: round(v / 1024, 1) for k, v in mi.items()}
                if mi:
                    avail_min = rec['mem_mb']['MemAvailable'] if avail_min is None else min(avail_min, rec['mem_mb']['MemAvailable'])
                    swap_used_max = max(swap_used_max, rec['mem_mb'].get('SwapTotal', 0) - rec['mem_mb'].get('SwapFree', 0))
                rec['pgmajfault'] = (read_kv('/proc/vmstat', {'pgmajfault'}) or {}).get('pgmajfault', 0) - vm0
                if now - last_temp >= a.temp_every:
                    last_temp = now
                    v = vcgencmd()
                    if v:
                        rec.update(v)
                        if 'temp_c' in v:
                            temp_max = v['temp_c'] if temp_max is None else max(temp_max, v['temp_c'])
                        if v.get('throttled') not in (None, '0x0'):
                            throttled.add(v['throttled'])
                fo.write(json.dumps(rec) + '\n')
                n += 1
                if a.duration and now - t0 >= a.duration:
                    break
                if a.stop_when_gone and seen and not rec['procs']:
                    break
                time.sleep(max(0.0, 1.0 / a.hz - (time.time() - now)))
        except KeyboardInterrupt:
            pass

    cg_last = read_cgroup(cg) or {}
    summary = dict(
        samples=n, duration_s=round(time.time() - t0, 1), cgroup=cg,
        procs={pid: dict(cmd=seen[pid], **{f'max_{k}_mb': v for k, v in peak.get(pid, {}).items()}) for pid in seen},
        cgroup_peak_mb=round(cg_last['memory.peak'] / 2 ** 20, 1) if 'memory.peak' in cg_last else None,
        sum_rss_peak_mb_sampled=round(sum_rss_max, 1),
        mem_available_min_mb=avail_min, swap_used_max_mb=round(swap_used_max, 1),
        pgmajfault_total=(read_kv('/proc/vmstat', {'pgmajfault'}) or {}).get('pgmajfault', 0) - vm0,
        temp_max_c=temp_max, throttled_seen=sorted(throttled),
    )
    with open(os.path.splitext(a.out)[0] + '.summary.json', 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
