import json,re,sys
def parse(path):
    txt=open(path).read()
    m=re.search(r"RESULT_JSON_BEGIN(.*?)RESULT_JSON_END", txt, re.S)
    if not m:
        print("NO_JSON in",path); return
    d=json.loads(m.group(1))
    v=d["verdict"]
    print(f"  verdict: status={v['status']} exit={v['exit_code']} perf_ok={v['performance_ok']}")
    for s in d["per_shape"]:
        print(f"  M={s['axes']['M']:>4}  cand={s['candidate_us']:.3f}us  p90={s['candidate_us_p90']:.3f}  bw={s['bw_util']*100:.2f}%  calc_diff={s['calc_diff']:.1e} post={s['post_timing_calc_diff']:.1e} verdict={s['shape_verdict']}")
if __name__=="__main__":
    parse(sys.argv[1])
