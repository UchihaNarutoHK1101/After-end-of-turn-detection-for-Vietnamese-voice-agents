import sys,pyarrow.parquet as pq,pyarrow.compute as pc,pyarrow as pa,collections
from concurrent.futures import ProcessPoolExecutor
def f(p):
    t=pq.read_table(p,columns=['language']);n=t['language'].to_pylist()
    if 'vie' not in n: return None,collections.Counter(n)
    t=pq.read_table(p,filters=[('language','=','vie')]);return t,collections.Counter(n)
if __name__=='__main__':
    ts=[]
    with ProcessPoolExecutor(3) as ex:
        for p,(t,c) in zip(sys.argv[2:],ex.map(f,sys.argv[2:])):
            print(p,sum(c.values()),c['vie'])
            if t is not None: ts.append(t)
    t=pa.concat_tables(ts);pq.write_table(t,sys.argv[1]);print(t.num_rows,t.schema.names)
    import json
    m=t.drop(['audio']).to_pylist()
    print(m[:2]);print(collections.Counter((x['dataset'],x['synthetic'],x['endpoint_bool'],x['midfiller'],x['endfiller']) for x in m))
