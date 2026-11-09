# LAYERS = (6, 7, 8, 9) - BASELINE - LAB PHASE

{
  "chunk_size": 510,
  "hidden_dim": 256,
  "n_hidden_layers": 2,
  "dropout": 0.5,
  "lr": 0.0003,
  "weight_decay": 0.1,
  "epochs": 6
}


experiment,role,condition,epochs,doc_accuracy,doc_macro_f1,f1_ci_low,f1_ci_high
lab_fiction_to_nonfiction,VL,baseline,6,0.9038461538461539,0.8965554947116292,0.8200911906689818,0.9448828454789552
lab_nonfiction_to_fiction,VL,baseline,6,0.8445945945945946,0.8454905072630825,0.785604123329301,0.8919676592942559
lab_ingenre_fiction_70_30,VL_INGENRE,baseline,6,1.0,1.0,1.0,1.0


# LAYERS = (6, 7, 8, 9) - MASKED - LAB PHASE


{
  "chunk_size": 510,
  "hidden_dim": 256,
  "n_hidden_layers": 2,
  "dropout": 0.3,
  "lr": 0.0003,
  "weight_decay": 0.0001,
  "epochs": 6
}

experiment,role,condition,epochs,doc_accuracy,doc_macro_f1,f1_ci_low,f1_ci_high
lab_fiction_to_nonfiction,VL,masked,6,0.9326923076923077,0.9292511391481642,0.8609671168179891,0.9743688452248236
lab_nonfiction_to_fiction,VL,masked,6,0.8851351351351351,0.8871719555454813,0.8326717796807221,0.9286490757129703
lab_ingenre_fiction_70_30,VL_INGENRE,masked,6,1.0,1.0,1.0,1.0



# LAYERS = (12, ) - BASELINE - LAB PHASE

{
  "chunk_size": 510,
  "hidden_dim": 256,
  "n_hidden_layers": 1,
  "dropout": 0.3,
  "lr": 0.0003,
  "weight_decay": 0.0001,
  "epochs": 4
}

experiment,role,condition,epochs,doc_accuracy,doc_macro_f1,f1_ci_low,f1_ci_high
lab_fiction_to_nonfiction,VL,baseline,4,0.875,0.8661840296455682,0.7760085972282328,0.9217982749009493
lab_nonfiction_to_fiction,VL,baseline,4,0.8108108108108109,0.811012302059653,0.7360782972583928,0.8686510115459335
lab_ingenre_fiction_70_30,VL_INGENRE,baseline,4,0.9777777777777777,0.9736263736263736,0.9076923076923078,1.0

# LAYERS = (12, ) - MASKED - LAB PHASE


{
  "chunk_size": 510,
  "hidden_dim": 256,
  "n_hidden_layers": 2,
  "dropout": 0.7,
  "lr": 0.0003,
  "weight_decay": 0.0001,
  "epochs": 17
}


experiment,role,condition,epochs,doc_accuracy,doc_macro_f1,f1_ci_low,f1_ci_high
lab_fiction_to_nonfiction,VL,masked,17,0.9038461538461539,0.8912822591752357,0.8069559113329295,0.9477957029561449
lab_nonfiction_to_fiction,VL,masked,17,0.7972972972972973,0.7947653240756691,0.7078446095752922,0.8562140183088326
lab_ingenre_fiction_70_30,VL_INGENRE,masked,17,0.9777777777777777,0.9780219780219781,0.9120879120879122,1.0
