"""Reproduce the coupled panels using the supplied upstream data, from this directory."""
from pathlib import Path
import os,sys,subprocess
root=Path(__file__).resolve().parent
def main():
    if sys.argv[1:] not in ([],['--resume']):raise SystemExit('python run_o.py [--resume]')
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    working=Path(os.environ.get('WALL_WORK',str(root/'scratch_o'))).resolve()
    if working.exists() and any(working.iterdir()) and '--resume' not in sys.argv:
        raise SystemExit('Choose an empty WALL_WORK for a new run. Use --resume only for the same release, inputs and solver settings.')
    working.mkdir(exist_ok=True,parents=True)
    os.environ['WALL_WORK']=str(working)
    if os.name!='nt': os.environ.setdefault('NUMBA_CACHE_DIR',str(working/'jit'))
    for upstream in ['material','sharing','length_series','all_episodes']:
        assert (root/'results'/(upstream+'.csv')).is_file(),upstream
    for module in ('plates_o','growth_o','control_o','assess_o','compare_o','capacity_o',
                   'capacity_tables_o','right_o','common_o','substeps_o','factor_o','difference_o','asynchronous_p','paired_p','control_p','figure17_o',
                   'starts_o','growth_o control','curves_o','contact_o','contact_tables_o','resolution_o','ends_o','endpoint_o','figure18_o'):
        key,*args=module.split()
        print('Running',module,flush=True)
        subprocess.run([sys.executable,'-B',key+'.py',*args],cwd=root,check=True)
    print('Derived tables in results/. Compressed arrays and contact history samples are retained at',working)
if __name__=='__main__':main()

