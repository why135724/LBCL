import re,torch
CLASSES=2
EVAL_BATCH=8
CONTEXT=1024
SYSTEM=''
def messages(row):
 return [{'role':'system','content':SYSTEM},{'role':'user','content':f"Text: {row['text']}, Category options: {row['category']}"}]
def bca(labels,predictions):
 recalls=[]
 for c in range(CLASSES):
  inds=[i for i,y in enumerate(labels) if y==c];assert inds,'Missing evaluation class';recalls.append(sum(predictions[i]==c for i in inds)/len(inds))
 return sum(recalls)/CLASSES
def parse_label(text):
 clean=text.strip().replace('**','').replace('`','');digits=''.join(str(c) for c in range(CLASSES));clean=re.sub(r'''['"](['''+digits+r'''])['"]''',r'\1',clean)
 if clean in set(digits):return int(clean),'exact_label'
 found=[]
 patterns=[r'\b(?:category|class|label|answer|prediction|type)\b[^.\n!?]{0,120}?\b(?:is|would be|should be)\s*[:=]?\s*([D])\b',r'\b(?:category|class|label|answer|prediction|type)\s*[:=]?\s+([D])\b',r'\b(?:category|class|label|answer|prediction|type)\s*[:=]\s*([D])\b',r'^([D])\s*(?:[.)\n:]|\(|$)']
 for pattern in patterns:found.extend(int(x) for x in re.findall(pattern.replace('[D]','['+digits+']'),clean,flags=re.I))
 unique=set(found)
 return (next(iter(unique)),'explicit_assertion') if len(unique)==1 else (-1,'conflicting_assertions' if len(unique)>1 else 'no_explicit_label')
@torch.inference_mode()
def evaluate(model,tokenizer,rows,label_ids=None,likelihood=False):
 model.eval();tokenizer.padding_side='left';records=[]
 for start in range(0,len(rows),EVAL_BATCH):
  block=rows[start:start+EVAL_BATCH];prompts=[tokenizer.apply_chat_template(messages(r),tokenize=False,add_generation_prompt=True) for r in block];inputs=tokenizer(prompts,padding=True,return_tensors='pt',add_special_tokens=False).to('cuda');assert inputs['input_ids'].shape[1]+64<=CONTEXT,'No silent truncation'
  if likelihood:
   with torch.autocast('cuda',dtype=torch.bfloat16):output=model(**inputs,use_cache=False,logits_to_keep=1)
   logits=output.logits[:,-1,:].float();selected=logits[:,label_ids];pred=selected.argmax(-1).tolist();logprob=logits.double().log_softmax(-1)[:,label_ids]
   for i,r in enumerate(block):records.append({'subject_id':r['subject_id'],'trial_id':r['trial_id'],'label':int(r['output']),'prediction':pred[i],'label_log_probabilities':logprob[i].tolist(),'probabilities_conditioned_on_classes':selected[i].softmax(-1).tolist()})
  else:
   with torch.autocast('cuda',dtype=torch.bfloat16):result=model.generate(**inputs,max_new_tokens=64,do_sample=False,use_cache=True,repetition_penalty=1.0,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
   suffix=result[:,inputs['input_ids'].shape[1]:];texts=tokenizer.batch_decode(suffix,skip_special_tokens=True)
   for r,text,ids in zip(block,texts,suffix):
    prediction,rule=parse_label(text);records.append({'subject_id':r['subject_id'],'trial_id':r['trial_id'],'label':int(r['output']),'prediction':prediction,'generated_text':text,'parse_rule':rule,'hit_token_limit':len(ids)==64 and tokenizer.eos_token_id not in ids.tolist()})
 return bca([r['label'] for r in records],[r['prediction'] for r in records]),records
def evaluate_likelihood(model,tokenizer,rows,label_ids):return evaluate(model,tokenizer,rows,label_ids,likelihood=True)
