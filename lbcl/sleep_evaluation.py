"""Single generation prefill supplies both unchanged greedy64 and raw label likelihood."""
import torch
from . import evaluation as E
@torch.inference_mode()
def evaluate_both(model,tokenizer,rows,label_ids):
 assert E.EVAL_BATCH==1,'Batch1 only: larger batches failed parity'
 model.eval();tokenizer.padding_side='left';generated=[];likelihood=[]
 for r in rows:
  prompt=tokenizer.apply_chat_template(E.messages(r),tokenize=False,add_generation_prompt=True);inputs=tokenizer([prompt],padding=True,return_tensors='pt',add_special_tokens=False).to('cuda');assert inputs['input_ids'].shape[1]+64<=E.CONTEXT,'No silent truncation'
  with torch.autocast('cuda',dtype=torch.bfloat16):result=model.generate(**inputs,max_new_tokens=64,do_sample=False,use_cache=True,repetition_penalty=1.0,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,return_dict_in_generate=True,output_logits=True)
  logits=result.logits[0].float();selected=logits[:,label_ids];pred=int(selected.argmax(-1)[0]);logprob=logits.double().log_softmax(-1)[:,label_ids]
  suffix=result.sequences[:,inputs['input_ids'].shape[1]:];text=tokenizer.batch_decode(suffix,skip_special_tokens=True)[0];parsed,rule=E.parse_label(text);ids=suffix[0]
  generated.append({'subject_id':r['subject_id'],'trial_id':r['trial_id'],'label':int(r['output']),'prediction':parsed,'generated_text':text,'parse_rule':rule,'hit_token_limit':len(ids)==64 and tokenizer.eos_token_id not in ids.tolist()})
  likelihood.append({'subject_id':r['subject_id'],'trial_id':r['trial_id'],'label':int(r['output']),'prediction':pred,'label_log_probabilities':logprob[0].tolist(),'probabilities_conditioned_on_classes':selected[0].softmax(-1).tolist()})
  del result,logits,selected,logprob,inputs
 return E.bca([r['label'] for r in generated],[r['prediction'] for r in generated]),generated,E.bca([r['label'] for r in likelihood],[r['prediction'] for r in likelihood]),likelihood
