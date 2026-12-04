# DeepLearningProject
Final Project for the Deep Learning Course at AU - stads UVA:550211U001

# Refactor comments:

General: 
-----------------------------------------------------------------------
Do we care about printing anymore - lets delete most of it to ligthen the solution?
Let's delete all timings?


project_pipeline:
-----------------------------------------------------------------------
81-103: Do we care about this check, maybe the final solution should only use cluster?

112-128: Let's only be on the cluster and remove all local?

139-162: Delete test run? we only need --full-run an --do-MET

207: delete time count

218: MlmCollator - is there a already existing function for this?

421-426: delete sanity check

710-715: remove

jsonDataset:
-------------------------------------------------------------------------
124-129: if we dont ever specify max_chunk when using MlmCollator(), why have the > 1 if sentence - delete?

237-245: delete
255-259: delete


ModelSetup:
-------------------------------------------------------------------------
I tried giving more comments to mlp and transformers, but please also help make it more understandable if you can. I think it would be good to really make it explicit that we understand what we are doing here and why


ModelFunction:
-------------------------------------------------------------------------
All of these are unused as we instead use Trainer from huggingface
- train_model_unsupervised
- validate_model_unsupervised
- train_model_supervised
- validate_model_supervised
- test_model_supervised
- train_model_distill
- validate_model_distillation
- eval_sigmoid_05

Also delete
- DistillationTrainer, because DualDistillationTrainer is the one used
