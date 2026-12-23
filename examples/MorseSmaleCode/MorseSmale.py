# -*- coding: utf-8 -*-
"""
Created on Mon Apr 20 15:57:29 2020

@author: calvi
"""

import nglpy as ngl
import numpy as np
import topopy
from plyfile import PlyData, PlyElement
from IndexSorting import SortIndex
from mpl_toolkits import mplot3d
import matplotlib.pyplot as plt



filename_base = "data/r08"

#just a Helper class to run some functions 
si = SortIndex() 

# read in the ply object file 
plydata = PlyData.read(filename_base + '.ply')

# create an empty edges list array 
n_edges = np.empty([0, 2], dtype=int)

# populating the edges list 
for i in range(len(plydata['face'].data['vertex_indices'])):
    n_edges = si.output_edges(n_edges, plydata['face'].data['vertex_indices'][i])
   
# sort by column 0, then by column 1, easier to remove dulplicate
# this only works for closed manifold, might not be useful if the ply mesh has boundaries 
n_edges = n_edges[ np.lexsort( (n_edges[:, 1] , n_edges[:, 0]) ) ] 

n_edges = si.unique_edges(n_edges)


# printing information relating to edges 
# for i in range(n_edges.shape[0]):
#     if n_edges[i][0] != 0 :
#         break 
#     print(n_edges[i])

print(n_edges.shape)


edges_tuples = [] 
for i in range(n_edges.shape[0]):
    edges_tuples += [(n_edges[i][0], n_edges[i][1])]
    
print(len(edges_tuples))

# now we populate the X, the location of the points 
X = np.empty([0, 3], dtype=float)

#print(len(plydata.elements[0].data))
for i in range(len(plydata.elements[0].data)):
     pos = [] 
     for j in range(3):
         pos += [plydata.elements[0].data[i][j]]
        
     X = np.append(X, [pos] , axis = 0)
 
#print(type(X[0][0]))    
#print(X)

# now we read the file for the K1 and K2 
k1, k2 = si.read_curvature(filename_base + ".txt")
k1= np.array(k1)
 
    
#now we try to get the morse smale function 
graph = ngl.PrebuiltGraph(edges_tuples)
msc = topopy.MorseSmaleComplex(graph=graph,gradient='steepest',normalization='feature')
msc.build(X, k1)
partitions = msc.get_partitions(persistence=0.8) 

f = open(filename_base + '-partitions.txt', 'w')


for k, v in partitions.items():
    for j in k :
        f.write(str(j))
        f.write(" ")
    f.write("\n"); 

    for j in v:
        f.write(str(j))
        f.write(" ")
    f.write("\n");
    
f.close()
