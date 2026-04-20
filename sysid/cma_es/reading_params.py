import numpy as np                                                                                                                                                                                                                                               
                                                                                                                                                                                                                                                                
data = np.load("cma_es/best_params.npz")                                                                                                                                                                                                                         
                
# see what's inside                                                                                                                                                                                                                                              
print(list(data.keys()))

# read individual arrays                                                                                                                                                                                                                                         
print("frictionloss:", data["frictionloss"])
print("armature:    ", data["armature"])                                                                                                                                                                                                                         
print("damping:     ", data["damping"])                                                                                                                                                                                                                          
print("best_score:  ", data["best_score"])
print("iteration:   ", data["iteration"])   
print("best RMS degrees:", np.degrees(np.sqrt(data["best_score"])))