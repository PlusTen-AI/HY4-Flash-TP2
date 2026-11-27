set -e
O=/work/dev/ref/raw2; mkdir -p $O
python3 -c "
import json
from tokenizers import Tokenizer
tok=Tokenizer.from_file('/models/Hy4-flash-EXL3-4bpw/tokenizer.json')
P=json.load(open('/work/results/ref/prompts_raw.json'))
code=open('/work/cache/exl3src/exllamav3/modules/mla_attn.py').read()
P['code_raw']=tok.encode(code,add_special_tokens=False).ids[:2048]
json.dump(P,open('$O/prompts.json','w')); print({k:len(v) for k,v in P.items()})"
env PYTHONPATH=/work/cache/exl3src:/work/cache/exl3stub TORCH_EXTENSIONS_DIR=/work/cache/exl3build TORCH_CUDA_ARCH_LIST=12.1 python3 tools/ref/exl3_cross.py --model /models/Hy4-flash-EXL3-4bpw --prompts $O/prompts.json --full-dump $O/x3
for sw in base res32 emb16 pre_round moe32 norm32 all; do
  echo "=== switch $sw"
  env HY4_REF_SW=$([ $sw = base ] || echo $sw) python3 tools/ref/hy4_ref.py --model /models/Hy4-flash-EXL3-4bpw --prompts $O/prompts.json --out $O/r_$sw --kl-ref $O/x3 2>&1 | grep -E "^\[ref\]|NLL|KL|Traceback|Error"
  rm -rf $O/r_$sw
done
