import argparse,asyncio,json,sys,tempfile,zipfile
from pathlib import Path
import httpx
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import Settings,create_app
from evaluate import run_questions,summarize
from scripts.verify_citations import verify_rows
from grounding import unsupported_literals
def unpack(archive, destination):
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if not (destination/info.filename).resolve().is_relative_to(destination.resolve()):
                raise ValueError("Unsafe ZIP path")
        z.extractall(destination)

async def main(args):
 with tempfile.TemporaryDirectory() as d:
  p=Path(d)
  unpack(args.dataset_a,p)
  unpack(args.dataset_c,p)
  with zipfile.ZipFile(args.questions) as z:
   qs=[json.loads(l) for l in z.read('eval_questions_A.jsonl').decode('utf-8-sig').splitlines() if l.strip()]
  settings=Settings(data_dir=p/'Dataset_A/documents', index_dir=p/'index')
  app=create_app(settings)
  summary={}
  async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
   a=await client.post('/index'); assert a.status_code==200,a.text
   summary['index_A']=a.json();assert a.json()['documents_indexed']==88 and not a.json()['errors']
   print('A:',a.json(),flush=True)
   # Local-only for all 30 queries gives retrieval metrics but does not test external success.
   all_local=[{**q,'mode':'local_only'} for q in qs]
   for strategy in ('baseline','final'):
    rows=await run_questions(client,all_local,strategy,1)
    r=summarize(rows)
    local=[row for row,q in zip(rows,qs) if q['mode']=='local_only']
    rlocal=summarize(local)
    summary['A_'+strategy]={'retrieval':{k:r[k] for k in ('search_labeled','hit_rate_at_1','hit_rate_at_5','recall_at_5','mrr_at_5')},'offline_local_only':{k:rlocal[k] for k in ('questions','responses','status_accuracy','refusal_precision','refusal_recall','errors')},'citation_verification':verify_rows(local,app.state.index)}
    print('A',strategy,summary['A_'+strategy],flush=True)
   local_gold=[q for q in qs if q['mode']=='local_only' and q['expected_doc_ids']]
   bad=[q['id'] for q in local_gold if unsupported_literals(q['reference_answer'],[c.text for c in app.state.index.chunks if c.doc_id in q['expected_doc_ids']])]
   summary['literal_reference_full_gold_docs']={'n':len(local_gold),'passed':len(local_gold)-len(bad),'failed_ids':bad,'note':'Reference values checked over all gold documents, not generated answers nor retrieved context.'}
   paraphrases=[json.loads(l) for l in (ROOT/'reports/paraphrases.jsonl').read_text().splitlines()]
   rows=await run_questions(client,paraphrases,'final',1)
   summary['offline_paraphrases']={'metrics':summarize(rows),'citation_verification':verify_rows(rows,app.state.index)}
   print('A paraphrases:',summary['offline_paraphrases'],flush=True)
   b=await client.post('/index',json={'data_dir':str(p/'Dataset_C/documents')}); assert b.status_code==200,b.text
   summary['index_C']=b.json(); assert b.json()['documents_indexed']==8 and not b.json()['errors']
   print('C:',b.json(),flush=True)
   rows=await run_questions(client,[json.loads(l) for l in (ROOT/'reports/demo.jsonl').read_text().splitlines()],'final',3)
   summary['C_offline']={'metrics':summarize(rows),'citation_verification':verify_rows(rows,app.state.index)}
   print('C offline:',summary['C_offline'],flush=True)
  summary['limitations']='ASGI HTTP requests, CPU TF-IDF + extractive; no real LLM or network, no Dataset B, no benchmark of new CPU selector with weights.'
  args.out.parent.mkdir(parents=True,exist_ok=True)
  args.out.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

if __name__=="__main__":
 parser=argparse.ArgumentParser(description="Offline reproducible A/C contract and retrieval audit.")
 parser.add_argument("--dataset-a",required=True,type=Path)
 parser.add_argument("--dataset-c",required=True,type=Path)
 parser.add_argument("--questions",required=True,type=Path)
 parser.add_argument("--out",type=Path,default=Path("evaluation/integration_audit.json"))
 asyncio.run(main(parser.parse_args()))
