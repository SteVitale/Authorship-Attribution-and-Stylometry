# # LAYERS = (6, 7, 8, 9) - BASELINE - EXAM PHASE

experiment,role,condition,epochs,doc_accuracy,doc_macro_f1,f1_ci_low,f1_ci_high
exam_fiction_to_nonfiction,TS,baseline,6,0.9753086419753086,0.9791666666666666,0.944915458937198,1.0
exam_nonfiction_to_fiction,TS,baseline,6,0.8539325842696629,0.8418638554428028,0.7449449470386635,0.9093463084795322
exam_ingenre_fiction_70_30,TS_INGENRE,baseline,6,0.9615384615384616,0.888888888888889,0.8333333333333334,1.0


# # LAYERS = (6, 7, 8, 9) - MASKED - EXAM PHASE

experiment,role,condition,epochs,doc_accuracy,doc_macro_f1,f1_ci_low,f1_ci_high
exam_fiction_to_nonfiction,TS,masked,6,0.9753086419753086,0.9791666666666666,0.944915458937198,1.0
exam_nonfiction_to_fiction,TS,masked,6,0.9213483146067416,0.9130216846463988,0.8386952468696109,0.9652937721201788
exam_ingenre_fiction_70_30,TS_INGENRE,masked,6,0.9615384615384616,0.888888888888889,0.8333333333333334,1.0




# # LAYERS = (12,) - BASELINE - EXAM PHASE

experiment,role,condition,epochs,doc_accuracy,doc_macro_f1,f1_ci_low,f1_ci_high
exam_fiction_to_nonfiction,TS,baseline,4,0.9012345679012346,0.8967313388366019,0.8087004147812973,0.9573194444444445
exam_nonfiction_to_fiction,TS,baseline,4,0.8202247191011236,0.8211388611388613,0.7208432608496982,0.8892838068364384
exam_ingenre_fiction_70_30,TS_INGENRE,baseline,4,0.9615384615384616,0.888888888888889,0.8333333333333334,1.0




# # LAYERS = (12,) - MASKED - EXAM PHASE

experiment,role,condition,epochs,doc_accuracy,doc_macro_f1,f1_ci_low,f1_ci_high
exam_fiction_to_nonfiction,TS,masked,17,0.9506172839506173,0.9537698412698413,0.9035912698412699,0.9907368421052631
exam_nonfiction_to_fiction,TS,masked,17,0.9550561797752809,0.9487829803047194,0.8822083333333334,0.989477582846004
exam_ingenre_fiction_70_30,TS_INGENRE,masked,17,0.9615384615384616,0.888888888888889,0.8333333333333334,1.0

