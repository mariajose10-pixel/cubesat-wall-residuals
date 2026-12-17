"""Replay from recorded FE response vectors, starting without test labels."""
from project import *
import forecast,probes,gate,assessment,diagnostics,stresscheck,matched
def validate(ref,calc,keys,metrics):
    def idx(p):
        a=assessment.load(p)
        out={tuple(r[k] for k in keys):r for r in a}
        assert len(out)==len(a)
        return out
    x,y=idx(ref),idx(calc)
    assert x.keys()==y.keys()
    for i in x:
        for k in metrics:
            assert np.isclose(float(x[i][k]),float(y[i][k]),rtol=2e-5,atol=3e-6),(i,k,x[i][k],y[i][k])
    print('Checked',len(x),calc)
def main():
    if not __debug__:raise RuntimeError('Assertions required')
    data=read(ROOT/'features.json')
    f,_,log,_=forecast.compute(data)
    g,c=gate.run(data)
    p,r=probes.compute(data)
    for name,rows in [('predictions',f),('training',log),('source_lofo',forecast.source_diagnostics(data['3U'])),('gate_forecasts',g),('gate_choices',c),('probe_forecasts',p),('probe_fields',r)]:
        csvout(ROOT/(name+'.csv'),rows)
    assessment.main()
    diagnostics.main();stresscheck.main();matched.main()
    shutil.copyfile(ROOT/'refinement.csv',ROOT/'tables/refinement.csv')
    validate('reference.csv','tables/endpoints.csv',['size','n','method'],['fabs','rabs','accepted','false_accept','two_g'])
    if (ROOT/'matched_reference.csv').exists():
        validate('matched_reference.csv','tables/matched.csv',['size','n','representation'],['peak','loads','wins'])
    if '--plots' not in sys.argv:
        import comparison
        comparison.sweep()
    if '--plots' in sys.argv:
        import displays,mechanism_plot,comparison
        for f in [displays.walls,displays.curves,displays.pairedfig,displays.constraints,displays.costs,displays.training,mechanism_plot.main,comparison.main]:f()
if __name__=='__main__':main()
