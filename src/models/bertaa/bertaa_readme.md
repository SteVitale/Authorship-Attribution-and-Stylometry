# BertAA
Training is divided into 2 phases:
1. **Fine-tuning**: encoder + linear head, train the encoder using LoRA using the cross-entropy,
2. **SVM**: throw away the linear head and train the SVM on the fine-tuned encodings