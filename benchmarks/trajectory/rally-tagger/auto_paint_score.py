from auto_paint import root, out, read_rows, Path, json
from paint_check import cameras, paired
from stereo_check import compare, index, intersect, auxiliary, accurate_intervals
def main():
    rows,_,_=cameras()
    tracks=[intersect(rows[56],rows[58],-.321+e) for e in (0,-.008,.008)]
    result={'clips':{p.stem:json.loads(p.read_text())['metrics'] for p in sorted(out.glob('*.json'))}}
    for model in ('ball','v5b-real'):
        r=result[model]={}
        refs=index(read_rows(Path('../abcd/labeled/test.jsonl')))
        details=[{},{}]
        for base,d,name in zip((root,out),details,('original','auto')):
            scores=compare(refs,model,tracks,base/'test',d)
            r[name]={k:v['timed'] for k,v in scores.items()}
            review=index(read_rows(root/'review/ref.jsonl'))
            r[name]['review']={arm:len(accurate_intervals(review,base/'review'/model,arm)[2])
                               for arm in scores}
        for arm in ('adaptive','global'):
            r[arm]={k:paired(*[{i:s[k] for i,s in d[arm].items() if s['gap']>70.01} for d in details])
                    for k in ('distance','speed')}
        for j,lag in [(58,-.611),(59,-.033)]:
            errors=[{},{}]
            for base,d in zip((root,out),errors):
                auxiliary(rows,refs,model,j,lag,.285,base/'test',d)
            r[f'57-{j}']=paired(*errors)
        print(model,r)
    Path(__file__).with_name('auto-paint-results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
