# -*- coding: utf-8 -*-
"""
Created on Thu May 14 13:52:08 2020

@author: calvi
"""
import numpy as np

class SortIndex: 
    
    
    
    def read_curvature(self, filename):
        
        k1 = [] 
        k2 = []
        
        fulltext = []         
        file = open(filename, "r")
        for line in file:
                        
            if line[-1:] == "\n":
                line = line[:-1]
            
            line = line.split(' ') # this becomes a list of strs 
            line = line[:-1] #there is an empty item at the last 
            
            line = [float(i) for i in line]
            
            k1 += [line[-2]]
            k2 += [line[-1]]
            
            
        return k1,k2
    
    
    
    
    # full_edge_list contains 2D array of edge numbering
    # current_triangle_list is a 3-tuple 
    def output_edges(self, full_edge_list, current_triangle_list):
        a = current_triangle_list[0]
        b = current_triangle_list[1]
        c = current_triangle_list[2]
        
        if ( a < b ):
            full_edge_list = np.append(full_edge_list, [[a,b]], axis = 0 )
        else:
            full_edge_list = np.append(full_edge_list, [[b,a]], axis = 0 )
        
        if ( b < c ):
            full_edge_list = np.append(full_edge_list, [[b,c]], axis = 0 )
        else:
            full_edge_list = np.append(full_edge_list, [[c,b]], axis = 0 )
        
        if ( a < c ):
            full_edge_list = np.append(full_edge_list, [[a,c]], axis = 0 )
        else:
            full_edge_list = np.append(full_edge_list, [[c,a]], axis = 0 )
        
        return full_edge_list
    
    # given a set of edges, return only unique edges 
    def unique_edges(self, full_edge_list):
        n_edges = np.empty([0, 2], dtype=int)
        
        #set it to the first index 
        index = full_edge_list[0][0]
        elist = [] 
        i = 0 
        while i != full_edge_list.shape[0] :
            
            # either a new index is found, or reach the end 
            if ((full_edge_list[i][0] != index ) or (i == full_edge_list.shape[0] - 1)):
                # do the processing 
                elist = set(elist) # gets the unique list 
                for j in elist :
                    n_edges = np.append(n_edges, [[index, j]], axis = 0) 
                
                elist = [] # empty list 
                index = full_edge_list[i][0] 
            
            elist += [full_edge_list[i][1]]
                                    
            i += 1 
        
        return n_edges 
            
            
            
            
            