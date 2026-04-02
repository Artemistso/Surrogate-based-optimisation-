# loop multi tree + visualisation 

import gamspy as gp
from gamspy import Container, Set, Parameter , Equation, Model , Sum, Sense, Variable, Ord
import math
import numpy as np 
import pandas as pd
from collections import defaultdict
import csv
import random as python_random
from sklearn.model_selection import train_test_split
import sys
from sklearn_extra.cluster import KMedoids
import pandas as pd
import plotly.graph_objs as go
import webbrowser
import tempfile
import time
import plotly.graph_objects as go
from sklearn.datasets import make_regression

seeda = 96
np.random.seed(seeda)
python_random.seed(seeda)
rng = np.random.RandomState(seeda)


X, Y = make_regression(
    n_samples=2000,
    n_features=20,
    n_targets=2,
    random_state=seeda
)
df = pd.DataFrame(X, columns=[f"X{i+1}" for i in range(X.shape[1])])

df["Y1"] = Y[:, 0]
df["Y2"] = Y[:, 1]
inputnames = [f"X{i+1}" for i in range(8)]
outputnames = ["Y1", "Y2"]
outputs = ["Y1"]
outputsD = ["Y2"]
dfin = df[inputnames]
dfout = df[outputnames]

scaled_lb_dict = {input_name: value for input_name, value in zip(inputnames, df[inputnames].min(axis=0))}
scaled_ub_dict = {input_name: value for input_name, value in zip(inputnames, df[inputnames].max(axis=0))}

factors = ['m' + str(i+1) for i in range(len(inputnames))]
input_to_factor_map = {factors[i]: inputnames[i] for i in range(len(factors))}
responses_gams = ['r' + str(i+1) for i in range(len(outputnames))]
responses_to_output_map = {responses_gams[i]: outputnames[i] for i in range(len(responses_gams))}

clusters =100
alpha = 0 
kmedoids = KMedoids(n_clusters=clusters, random_state=32).fit(dfin)


medoids =kmedoids.cluster_centers_
medoids2 = kmedoids.medoid_indices_

# Select the inputs and outputs based on the medoid indices
df_selected_inputs = df.loc[kmedoids.medoid_indices_, inputnames]
df_selected_outputs = df.loc[kmedoids.medoid_indices_, outputnames]

# Combine the inputs and outputs into a single DataFrame
df2 = pd.concat([df_selected_inputs, df_selected_outputs], axis=1).reset_index(drop=True)

tlimit = 100

depth = 2
dfusing = df2
counter = 0 
while counter < 2 : 
    num_nodes = 2**(depth+1) - 1
    num_features = 8
    num_responses = 2
    num_samples = dfusing['X1'].count()       

    list_of_nodes = ["t{}".format(i) for i in range(1, num_nodes + 1)]
    list_of_samples = ["s{}".format(i) for i in range(1, num_samples + 1)]
    list_of_features = ["m{}".format(i) for i in range(1, num_features + 1)]
    list_of_responses = ["r{}".format(i) for i in range(1, num_responses + 1)]

    #r1=Yield, r2 = ImpD

    Co = Container()
    s = Set(Co,'s', description= 'samples', records = list_of_samples)
    m = Set(Co,'m', description= 'features', records = list_of_features)
    t = Set(Co,'t', description= 'nodes', records = list_of_nodes)
    r = Set(Co,'r', description= 'responses', records = list_of_responses)
    d = Set(Co,'d', description= 'direction', records = ['left','right'])

    tL = Set(Co, name = 'tL', domain = [t], description='leaf node')
    tB = Set(Co, name = 'tB', domain = [t], description='branch node')

    tt = gp.Alias(Co, name = "tt", alias_with = t)
    ttt = gp.Alias(Co, name = "ttt", alias_with = t)
    ss = gp.Alias(Co, name = "ss", alias_with = s)
    mm = gp.Alias(Co, name = "mm", alias_with = m)
    #mmm = gp.Alias(Co, name = "mmm", alias_with = m)

    anc = Set(Co, name = 'anc', domain = [t,tt], description='node tt is an ancestor of node t')
    Right = Set(Co, name = 'Right', domain = [t], description='node t is a right child')
    Left = Set(Co, name = 'Left', domain = [t], description='node t is a left child')
    Tree = Set(Co, name = 'tree', domain = [t,tt,d], description=' t is the (immediate) ancestor node of tt in the d(right or left) side')
    path = Set(Co, name = 'path', domain = [t,tt,d], description='t is one (general) ancestor node of tt in the d(right or left) side')
    #siblings = Set(Co, name = 'siblings', domain = [t,tt], description='nodes t and tt are siblings')
    Parent = Set(Co, name = 'parent', domain = [t,tt], description='t is parent node of tt')
    t_temp =  Set(Co,name = "t_temp",domain = [t] ,description = "t_temp")
    t_temp2 =  Set(Co,name = "t_temp2",domain = [t] ,description = "t_temp2")
    t_check =  Set(Co,name = "t_check", domain = [t] ,description = "t_check")

    start_time = time.time()  

    t_check[t].where[(gp.Ord(t) < (gp.Card(t)/4)) ] = True
    Parent[t,tt].where[gp.Ord(tt) == 2*gp.Ord(t)] = True
    Parent[t,tt].where[gp.Ord(tt) == 2*gp.Ord(t)+1] = True

    tB[t].where[(gp.Ord(t) < (gp.Card(t)/2)) ] = True
    tL[t].where[(gp.Ord(t) > (gp.Card(t)/2)) ] = True


    for idx1,idx in enumerate(tB.toList()):
        t_temp[tt]=False
        t_temp[tt].where[gp.Ord(tt) == 2*(idx1+1)] = True 
        t_temp[tt].where[gp.Ord(tt) == 2*(idx1+1)+1] = True 
        for idx2,idx2_ in enumerate(t_temp.toList()):
            anc[t,tt].where[(t_temp[tt]) &(gp.Ord(t)== idx1+1)] = True


    for idx1,idx in enumerate(tB.toList()):
        t_temp[tt]=False
        t_temp[tt].where[(gp.Ord(tt) > idx1+1) &(gp.Ord(tt) <= 2*(idx1+1)+1)] = True 
        for idx2 in t_temp.records.values.tolist():
            Tree[t,tt,'left'].where[(gp.math.mod(Ord(tt),2) == 0 ) & anc[t,tt]] = True
            Tree[t,tt,'right'].where[(gp.math.mod(Ord(tt),2) == 1 ) & anc[t,tt]] = True
    
    for idx1,idx in enumerate(t_check.toList()):
        t_temp[tt]=False
        t_temp[tt].where[(gp.Ord(tt) >=2*(idx1+1)) &(gp.Ord(tt) <= 2*(idx1+1)+1)] = True 
        #print("idx",idx)
        for idx2,idx2_ in enumerate(t_temp.toList()):
            t_temp2[ttt]=False
            t_temp2[ttt].where[(gp.Ord(ttt) >=4*(idx1+1)) &(gp.Ord(ttt) <= 4*(idx1+1)+3)] = True 
            
            #print("idx2_",idx2_)
            #print("t_temp2.records",t_temp2.records)
            for idx3 in t_temp2.toList():
                #print("idx3",idx3)
                anc[t,ttt].where[(anc[t,idx2_]) & (anc[idx2_,ttt])] = True
            
    Right[t].where[(gp.math.mod(Ord(t),2) == 1 ) ] = True
    Left[t].where[(gp.math.mod(Ord(t),2) == 0)&(Ord(t)> 1)] = True

    for idx1,idx in enumerate(t_check.toList()):
        t_temp[tt]=False
        t_temp[tt].where[(gp.Ord(tt) >=2*(idx1+1)) &(gp.Ord(tt) <= 2*(idx1+1)+1)] = True 
        #print("idx",idx)
        for idx2,idx2_ in enumerate(t_temp.toList()):
            t_temp2[ttt]=False
            t_temp2[ttt].where[(gp.Ord(ttt) >=4*(idx1+1)) &(gp.Ord(ttt) <= 4*(idx1+1)+3)] = True 
            
            #print("idx2_",idx2_)
            #print("t_temp2.records",t_temp2.records)
            for idx3 in t_temp2.toList():
                #print("idx3",idx3)
                path[t,ttt,d].where[(Tree[t,idx2_,d]) & (anc[idx2_,ttt]) & (anc[t,ttt])] = True
                path[t,tt,d].where[Tree[t,tt,d]] = True   
    end_time = time.time()
    # Calculate the time difference
    execution_time = end_time - start_time
    print(f"DNN_execution_time: {execution_time} seconds")

    factors = ['m' + str(i+1) for i in range(len(inputnames))]
    #input_to_factor_map = {factors[i]: inputnames[i] for i in range(len(factors))}

    dfin = dfusing[inputnames]
    dfin = (dfin - dfin.min()).divide(dfin.max()-dfin.min())

    listfe = []
    for index, row in dfin.iterrows():
        for i, col_name in enumerate(inputnames):
            listfe.append([f's{index+1}', factors[i], row[col_name]])

    dfout = dfusing[outputs]
    dfout = (dfout - dfout.min()).divide(dfout.max()-dfout.min())
    listout = []
    for index, row in dfout.iterrows():
        for i, col_name in enumerate(outputs):
            listout.append([f's{index+1}', row[col_name]])

    dfoutD = dfusing[outputsD]
    dfoutD = (dfoutD - dfoutD.min()).divide(dfoutD.max()-dfoutD.min())
    listoutD = []
    for index, row in dfoutD.iterrows():
        for i, col_name in enumerate(outputsD):
            listoutD.append([f's{index+1}', row[col_name]])


    A = Parameter(Co, 'A', domain = [s,m], records = listfe)
    U = Parameter(Co, 'U', domain = [r])
    bigM = Parameter(Co, 'bigM', records = 1)
    Y_real = Parameter(Co, 'Y_real', domain = [s,r])
    Y_realYield = Parameter(Co, 'Y_realYield', domain = [s], records=listout)
    Y_realD = Parameter(Co, 'Y_realD', domain = [s], records = listoutD)
    Nmin = Parameter(Co, 'Nmin', records = 0.05 )
    ee = Parameter(Co, 'ee', domain = [m])
    
    Y_real[s,'r1'] = Y_realYield[s]
    Y_real[s,'r2'] = Y_realD[s]
    U[r] = 2


    C = Variable(Co, name = "C", domain = [m,t,r], type = 'free')
    C1 = Variable(Co, name = "C1", domain = [m,mm,t,r], type = 'free')
    C_plus = Variable(Co, name = "C_plus", domain = [m,t,r], type = 'free')
    C1_plus = Variable(Co, name = "C1_plus", domain = [m,mm,t,r], type = 'free')
    I = Variable(Co, name = "I", domain = [t,r], type = 'free')
    Pd = Variable(Co, name = "Pd", domain = [s,t,r], type = 'free')
    z = Variable(Co, name = "z", type = 'free')

    B = Variable(Co, name = "B", domain = [t], type = 'positive')
    Df = Variable(Co, name = "Df", domain = [s,r], type = 'positive')

    dd = Variable(Co, name = "dd", domain = [t], type = 'binary')
    W = Variable(Co, name = "W", domain = [m,t], type = 'binary')
    E = Variable(Co, name = "E", domain = [s,t], type = 'binary')
    Y = Variable(Co, name = "Y", domain = [t], type = 'binary')
    MAEYIELD = Variable(Co,name = 'MAEYIELD', type = 'positive')
    MAEImpD = Variable(Co,name = 'MAEImpD', type = 'positive')



    eq1 = Equation(Co, 'eq1',domain = [t])
    eq2 = Equation(Co, 'eq2',domain = [t])
    eq3 = Equation(Co, 'eq3',domain = [t,tt])
    eq4 = Equation(Co, 'eq4',domain = [s,t,tt])
    eq5 = Equation(Co,'eq5',domain = [s,t,tt])
    eq6 = Equation(Co,'eq6',domain = [s,t,r])
    eq7 = Equation(Co,'eq7',domain = [s,t,r])
    #eq6D = Equation(Co,'eq6',domain = [s,t])
    #eq7D = Equation(Co,'eq7',domain = [s,t])
    eq8 = Equation(Co,'eq8',domain = [s,t,r])
    eq9 = Equation(Co,'eq9',domain = [s,t])
    eq10 = Equation(Co, 'eq10',domain = [t])
    eq11 = Equation(Co, 'eq11',domain = [s])
    eq12 = Equation(Co, 'eq12')
    eq13 = Equation(Co, 'eq13')
    eq14 = Equation(Co, 'eq14')
    eqnew1 = Equation(Co,'eqnew1',domain = [m,t,r])
    eqnew2 = Equation(Co,'eqnew2',domain = [m,t,r])
    eqnew3 = Equation(Co,'eqnew3',domain = [m,mm,t,r])
    eqnew4 = Equation(Co,'eqnew4',domain = [m,mm,t,r])
    
    
    eq1[t].where[tB[t]] = gp.Sum(m,W[m,t]) == dd[t]
    eq2[t].where[tB[t]] = B[t] <= dd[t]
    eq3[t,tt].where[tB[t]&Parent[tt,t]] = dd[t] <= dd[tt]
    eq4[s,tt,t].where[tB[tt]&tL[t]&path[tt,t,'left']] = gp.Sum(m,W[m,tt]*(A[s,m]+ee[m]))+0.0001<= B[tt] + bigM*(1-E[s,t])
    eq5[s,tt,t].where[tB[tt]&tL[t]&path[tt,t,'right']] = gp.Sum(m,W[m,tt]*A[s,m])>= B[tt] - bigM*(1-E[s,t])
    eq6[s,t,r].where[tL[t]] = Df[s,r] >= Y_real[s,r] - Pd[s,t,r] - U[r]*(1-E[s,t])
    eq7[s,t,r].where[tL[t]] = Df[s,r] >= Pd[s,t,r] - Y_real[s,r]  - U[r]*(1-E[s,t])
    eq8[s,t,r].where[tL[t]] = Pd[s,t,r] == gp.Sum(m,C[m,t,r]*A[s,m]) + gp.Sum(gp.Domain(m,mm).where[gp.Ord(m) == gp.Ord(mm)],C1[m,mm,t,r]*A[s,m]*A[s,mm]) + I[t,r]
    eq9[s,t].where[tL[t]] = E[s,t] <= Y[t]
    eq10[t].where[tL[t]] =gp.Sum(s,E[s,t]) >= Nmin*gp.Card(s)*Y[t]
    eq11[s] = gp.Sum(t.where[tL[t]],E[s,t]) == 1
    eq12[...] = z == Sum(gp.Domain(r,s),Df[s,r])/gp.Card(s) + alpha*(Sum(gp.Domain(m,t,r),C_plus[m,t,r])+ Sum(gp.Domain(m,mm,t,r),C1_plus[m,mm,t,r]))
    eq13[...] = MAEYIELD == Sum(s,Df[s,'r1'])/gp.Card(s)
    eq14[...] = MAEImpD == Sum(s,Df[s,'r2'])/gp.Card(s)
    eqnew1[m,t,r] = C_plus[m,t,r] >= C[m,t,r]
    eqnew2[m,t,r] = C_plus[m,t,r] >= - C[m,t,r]
    eqnew3[m,mm,t,r] = C1_plus[mm,m,t,r] >= C1[mm,m,t,r]
    eqnew4[m,mm,t,r] = C1_plus[mm,m,t,r] >= - C1[mm,m,t,r]
    

    Pd.up[s,t,r] = 1.4

    if counter == 1:
        

        Wb2 = Parameter(Co, name = "Wb2", domain = [m,t], records = wba)
        W.fx[m,t] = Wb2[m,t]

        Bb2 = Parameter(Co, name = "Bb2", domain = [t], records = bba)
        B.l[t] = Bb2[t]


        Yb2 = Parameter(Co, name = "Yb2", domain = [t], records = Yba)
        Y.l[t] = Yb2[t]

        ddb2 = Parameter(Co, name = "ddb2", domain = [t], records = ddba)
        dd.l[t] = ddb2[t]

        fixed_K = Parameter(Co, 'fixed_K', domain = [s,t])
        fixed_E = Parameter(Co, 'fixed_E', domain = [s,t])
        fixed_ee = Parameter(Co, 'fixed_ee', domain = [s,t])

        fixed_K[s,t].where[tB[t]] = gp.Sum(m,Wb2[m,t]*A[s,m])
        fixed_E[s,t].where[(fixed_K[s,t]>=Bb2[t]) & tB[t]] = 1
        fixed_E[s,t].where[(fixed_K[s,t]<Bb2[t]) & tB[t]] = 0
        fixed_ee[s,t].where[tL[t]] = gp.Product(tt.where[path[tt,t,'left']],1-fixed_E[s,tt])*gp.Product(tt.where[path[tt,t,'right']],fixed_E[s,tt])
        E.l[s,t] = fixed_ee[s,t]

        model = Model(Co,'tree_SU', equations=[eq1,eq2,eq3,eq4,eq5,eq6,eq7,eq8,eq9,eq10,eq11,eq12,eq13,eq14,eqnew1,eqnew2,eqnew3,eqnew4],  problem=gp.Problem.MIP,sense=Sense.MIN, objective=z)
        print(model.solve(options = gp.Options(relative_optimality_gap=0.0, threads=32, mip = 'gurobi', time_limit=tlimit), output = sys.stdout, solver='gurobi', solver_options={"mipstart": 1}))
        print('Yield MAE', MAEYIELD.records)
        print('ImpD MAE', MAEImpD.records)

    

    if counter ==0 : 
        
        model = Model(Co,'tree_SU', equations=[eq1,eq2,eq3,eq4,eq5,eq6,eq7,eq8,eq9,eq10,eq11,eq12,eq13,eq14,eqnew1,eqnew2,eqnew3,eqnew4],  problem=gp.Problem.MIP,sense=Sense.MIN, objective=z)
        print(model.solve(options = gp.Options(relative_optimality_gap=0.0, threads=32, mip = 'gurobi', time_limit=tlimit), output=sys.stdout))
        Wb = Parameter(Co, name = "Wb", domain = [m,t])
        Bb = Parameter(Co, name = "Bb", domain = [t])
        ddb = Parameter(Co, name = "ddb", domain = [t])
        Yb = Parameter(Co, name = "Yb", domain = [t])

        Wb[m,t] = W.l[m,t]
        Bb[t] = B.l[t]
        ddb[t] = dd.l[t]
        Yb[t] = Y.l[t]

        wba = Wb.records
        bba = Bb.records
        ddba = ddb.records
        Yba = Yb.records

        C1P0 = Parameter(Co, 'C1P0', domain = [m,mm,t,r])
        CP0 = Parameter(Co, 'CP0', domain = [m,t,r])
        IP0 = Parameter(Co, 'IP0', domain = [t,r])
    
    dfusing = df
    counter +=1 

Wb = Parameter(Co, name = "Wb", domain = [m,t])
Bb = Parameter(Co, name = "Bb", domain = [t])
ddb = Parameter(Co, name = "ddb", domain = [t])
Yb = Parameter(Co, name = "Yb", domain = [t])
Pdb = Parameter(Co, name = "Pdb" , domain = [s,t,r])
Eb = Parameter(Co, name = "EB", domain = [s,t])

Wb[m,t] = W.l[m,t]
Bb[t] = B.l[t]
ddb[t] = dd.l[t]
Yb[t] = Y.l[t]
Pdb[s,t,r] = Pd.l[s,t,r]
Eb[s,t] = E.l[s,t]


wbdf= pd.DataFrame(Wb.records)
bbdf = pd.DataFrame(Bb.records)
pddf = pd.DataFrame(Pdb.records)
ebdf = pd.DataFrame(Eb.records)


C1P = Parameter(Co, 'C1P', domain = [m,mm,t,r])
CP = Parameter(Co, 'CP', domain = [m,t,r])
IP = Parameter(Co, 'IP', domain = [t,r])

C1P[m,mm,t,r] = C1.l[m,mm,t,r]
CP[m,t,r] = C.l[m,t,r]
IP[t,r] = I.l[t,r]


tLdf = pd.DataFrame(tL.records)
dddf = pd.DataFrame(ddb.records)
parentdf = pd.DataFrame(Parent.records)
ancdf = pd.DataFrame(anc.records)
ybdf = pd.DataFrame(Yb.records)
c1pdf = pd.DataFrame(C1P.records)
cpdf = pd.DataFrame(CP.records)
ipdf = pd.DataFrame(IP.records)
yrealdf = pd.DataFrame(Y_real.records)

# Identify non-split parents
split_parents = wbdf['t'].unique()
non_split_parents = parentdf[~parentdf['t'].isin(split_parents)]['t'].unique()

# Create a mapping of child to parent
parent_map = parentdf.set_index('tt')['t'].to_dict()

# Recursive function to find the correct parent for each leaf node
def replace_leaf_with_parent(leaf):
    current_node = leaf
    while current_node in parent_map:
        parent_node = parent_map[current_node]
        if parent_node in non_split_parents:
            current_node = parent_node
        else:
            break
    return current_node

# Apply the function to replace leaf nodes in tLdf
new_tLdf = tLdf.copy()
new_tLdf['t'] = new_tLdf['t'].apply(replace_leaf_with_parent)

# Initial sample data and mean values for leaf nodes
sample_data = []
for t_key in tLdf['t'].unique():
    num = t_key[1:] 
    parameter = Parameter(Co, f'E{num}', domain=[s])
    parameter[s] = E.l[s, t_key]
    if parameter.records is not None:
        samples = parameter.records
        sample_data.append({'t_key': t_key, 'sample_count': len(samples)})
    else:
        sample_data.append({'t_key': t_key, 'sample_count': 0})

sample_df = pd.DataFrame(sample_data)
sample_counts_dict = {row['t_key']: row['sample_count'] for _, row in sample_df.iterrows()}

parent_sample_counts = {}

def calculate_parent_counts(parentdf, sample_counts, depth):
    # Initialize the parent_sample_counts dictionary with the initial sample counts
    parent_sample_counts = sample_counts.copy()

    for _ in range(depth):
        # Temporary dictionary to store updates for this depth level
        updated_counts = parent_sample_counts.copy()
        
        for parent in parentdf['t'].unique():
            # Get all children for the current parent
            children = parentdf[parentdf['t'] == parent]['tt'].tolist()
            
            # Sum the sample counts of the children
            total_samples = sum(parent_sample_counts.get(child, 0) for child in children)
            
            # Update the current parent’s sample count
            updated_counts[parent] = total_samples

        # Set parent_sample_counts to the updated counts after this depth level
        parent_sample_counts = updated_counts

    return parent_sample_counts


parent_sample_counts = calculate_parent_counts(parentdf, sample_counts_dict, depth)
print('parent sample counts:', parent_sample_counts)

mean_values_dict = {}
ebdf_pairs = set(ebdf[['s', 't']].itertuples(index=False, name=None))  # Create a set of valid (s, t) pairs
for r_key in pddf['r'].unique():
    filtered_pddf = pddf[pddf['r'] == r_key]
    filtered_pddf = filtered_pddf[filtered_pddf.apply(lambda row: (row['s'], row['t']) in ebdf_pairs, axis=1)]
    t_means = filtered_pddf.groupby('t')['value'].mean().to_dict()
    denormalized_means = {}
    
    for t_key, mean_value in t_means.items():
        output_name = responses_to_output_map.get(r_key, 'Unknown')  # Default to 'Unknown' if r_key is not found
    
        min_value = dfusing[output_name].min()
        max_value = dfusing[output_name].max()
        
        denormalized_mean_value = min_value + (mean_value * (max_value - min_value))
        
        denormalized_means[t_key] = denormalized_mean_value

    mean_values_dict[r_key] = denormalized_means

# Updated function to calculate branch means iteratively until all nodes are computed
def calculate_branch_means_iteratively(final_sample_counts, mean_values, parentdf):
    # Copy mean values to allow updates without altering original structure
    updated_means = {key: mean_values[key].copy() for key in mean_values}
    
    # Determine maximum number of iterations based on tree depth
    max_iterations = len(parentdf['t'].unique())
    
    # Loop until all branch means are calculated
    for _ in range(max_iterations):
        # Iterate over each parent in the tree structure
        for parent in parentdf['t'].unique():
            # Find children for each parent
            children = parentdf[parentdf['t'] == parent]['tt']
            
            # For each response, calculate the parent mean from children's means if possible
            for response in mean_values.keys():
                # Collect children means with non-zero sample counts
                children_means = [
                    updated_means[response].get(child, 0)
                    for child in children
                    if final_sample_counts.get(child, 0) > 0
                ]
                
                # Update the mean for the current parent if there are valid children means
                if children_means:
                    updated_means[response][parent] = sum(children_means) / len(children_means)
    
    return updated_means

# Run the corrected iterative calculation
updated_mean_values_dict = calculate_branch_means_iteratively(parent_sample_counts, mean_values_dict, parentdf)

def assign_positions(node_id, depth, pos, x_values, y_values, node_positions, level_counts):
    """Recursively assigns x, y positions to nodes in a tree based on depth and position."""
    if node_id is None:
        return

    # Calculate x and y values
    x = pos / (2 ** depth) + 1 / (2 ** (depth + 1))
    y = 1 - (depth * 0.3)  # y-spacing between levels

    # Store positions and update counts
    x_values[node_id] = x
    y_values[node_id] = y
    node_positions.append({'id': node_id, 'x': x, 'y': y})

    # Track how many nodes are at each level
    level_counts[depth] = level_counts.get(depth, 0) + 1

    t_k = f't{node_id}'
    if t_k in dddf['t'].values:
        left_child = tree_structure.get(node_id, {}).get('left')
        right_child = tree_structure.get(node_id, {}).get('right')
        assign_positions(left_child, depth + 1, pos * 2, x_values, y_values, node_positions, level_counts)
        assign_positions(right_child, depth + 1, pos * 2 + 1, x_values, y_values, node_positions, level_counts)

def create_tree_structure(node_id, current_depth, max_depth):
    """Recursively creates a binary tree structure up to max_depth."""
    if current_depth > max_depth:
        return None

    # Initialize the current node with left and right placeholders
    tree = {
        node_id: {
            'left': node_id * 2 if current_depth < max_depth else None,
            'right': node_id * 2 + 1 if current_depth < max_depth else None,
        }
    }

    # Recurse for left and right children if not at the maximum depth
    if current_depth < max_depth:
        left_subtree = create_tree_structure(node_id * 2, current_depth + 1, max_depth)
        right_subtree = create_tree_structure(node_id * 2 + 1, current_depth + 1, max_depth)

        # Update tree with recursively created left and right subtrees
        if left_subtree:
            tree.update(left_subtree)
        if right_subtree:
            tree.update(right_subtree)

    return tree

depth = depth + 1   
tree_structure = create_tree_structure(1, current_depth=1, max_depth=depth)

# Initialize position dictionaries and lists
x_values, y_values = {}, {}
node_positions = []
level_counts = {}

# Assign positions starting from the root node (id=1)
assign_positions(1, depth=0, pos=0, x_values=x_values, y_values=y_values, node_positions=node_positions, level_counts=level_counts)

'''
hover_text = [f"Node {node['id']}" for node in node_positions]
for node in node_positions:
    node_id = node['id']

    # Check if node is a leaf by ensuring it has no children in tree_structure
    sample_count = parent_sample_counts.get(f't{node_id}', None)
    hover_text_node = f"Node {node_id}"

    if sample_count is not None:
        hover_text_node += f"<br>Samples: {sample_count}"

        if sample_count > 0:
            for r_key, means in updated_mean_values_dict.items():
                if f't{node_id}' in means:
                    mean_value = means[f't{node_id}']
                    output_name = responses_to_output_map.get(r_key, 'Unknown Output')
                    hover_text_node += f"<br>Mean ({output_name}): {mean_value:.3g}"

    # Update hover text for the node
    hover_text[node_positions.index(node)] = hover_text_node

'''

hover_text = []
for node in node_positions:
    node_id = node['id']
    hover_text_node = f"Node {node_id}"

    sample_count = parent_sample_counts.get(f't{node_id}', None)
    if sample_count is not None:
        hover_text_node += f"<br>Samples: {sample_count}"
        
        if sample_count > 0:
            for r_key, means in updated_mean_values_dict.items():
                if f't{node_id}' in means:
                    mean_value = means[f't{node_id}']
                    output_name = responses_to_output_map.get(r_key, 'Unknown Output')
                    hover_text_node += f"<br>Mean ({output_name}): {mean_value:.3g}"
    
    relevant_cpdf = cpdf[cpdf['t'] == f't{node_id}']
    relevant_c1pdf = c1pdf[c1pdf['t'] == f't{node_id}']

    if not relevant_cpdf.empty or not relevant_c1pdf.empty:  # Show if at least one exists
        hover_text_node += "<br><b>Linear / Quadratic term coefficients:</b>"

        sorted_cpdf = relevant_cpdf.copy()
        sorted_cpdf['abs_valueQ'] = sorted_cpdf['value'].abs()  # Compute absolute values
        sorted_cpdf = sorted_cpdf.sort_values(by=['r', 'abs_valueQ'], ascending=[True, False])  # Sort

        # Track reported factors & responses to avoid duplication
        reported_pairs = set()

        # Process Linear Terms (cpdf)
        for _, row1 in sorted_cpdf.iterrows():
            factor_m = row1['m']
            response_r = row1['r']
            valueL = row1['value']

            matching_row = relevant_c1pdf[
                (relevant_c1pdf['m'] == factor_m) & 
                (relevant_c1pdf['r'] == response_r)
            ]
            valueQ = matching_row.iloc[0]['value'] if not matching_row.empty else None

            if valueL != 0 or (valueQ is not None and valueQ != 0):
                factor_name = input_to_factor_map.get(factor_m, f'Unknown Factor {factor_m}')[:2]
                response_name = responses_to_output_map.get(response_r, f'Unknown Response {response_r}')
                valueL_str = f"{valueL:.3g}" if valueL != 0 else "-"
                valueQ_str = f"{valueQ:.3g}" if valueQ is not None and valueQ != 0 else "-"

                hover_text_node += f"<br>{factor_name}, {response_name} : {valueL_str} / {valueQ_str}"
                reported_pairs.add((factor_m, response_r))  # Mark as reported

        # Process Quadratic Terms (c1pdf) if not already reported
        for _, row2 in relevant_c1pdf.iterrows():
            factor_m = row2['m']
            response_r = row2['r']
            valueQ = row2['value']

            if (factor_m, response_r) not in reported_pairs and valueQ != 0:
                factor_name = input_to_factor_map.get(factor_m, f'Unknown Factor {factor_m}')[:2]
                response_name = responses_to_output_map.get(response_r, f'Unknown Response {response_r}')
                hover_text_node += f"<br>{factor_name}, {response_name} : - / {valueQ:.3g}"


    relevant_ipdf = ipdf[ipdf['t'] == f't{node_id}']       
    if not relevant_ipdf.empty:
        hover_text_node += "<br><b>Constant term:</b>"
        for _, row in relevant_ipdf.iterrows():
            response_r = row['r']
            value = row['value']
            response_name = responses_to_output_map.get(response_r, f'Unknown Response {response_r}')
            hover_text_node += f"<br> {response_name} : {value:.3g}"

    hover_text.append(hover_text_node)

# Generate Plotly traces based on computed positions
node_trace = go.Scatter(
    x=[node['x'] for node in node_positions],
    y=[node['y'] for node in node_positions],
    mode='markers+text',
    text=[f"Node {node['id']}" for node in node_positions],  # Display node names
    hovertext=hover_text,
    hoverinfo='text',
    marker=dict(size=50, color='white',line=dict(color='lightblue', width=2)),
    
)
# Define edges based on the tree structure
edge_x = []
edge_y = []
annotations = []

for node_id, node_info in tree_structure.items():
    # Check if node_id has coordinates assigned
    if node_id in x_values and node_id in y_values:
        for child_key in ['left', 'right']:
            child_id = node_info.get(child_key)
            # Check if child exists and has coordinates
            if child_id is not None and child_id in x_values and child_id in y_values:
                edge_x += [x_values[node_id], x_values[child_id], None]
                edge_y += [y_values[node_id], y_values[child_id], None]

            # Calculate the midpoint for annotations
                mid_x = (x_values[node_id] + x_values[child_id]) / 2
                mid_y = (y_values[node_id] + y_values[child_id]) / 2
                
                # Add an offset to the y position for annotations
                offset = 0.03  # Adjust this value for more or less offset
                if child_key == 'left':
                    annotations.append(dict(x=mid_x, y=mid_y + offset, text="<", showarrow=False, font=dict(size=18, color="black")))
                else:
                    annotations.append(dict(x=mid_x, y=mid_y - offset, text="≥", showarrow=False, font=dict(size=18, color="black")))

means_offset = 0.08  # Initial offset for mean values

for node in node_positions:
    node_id = node['id']

    current_means_offset = 0  # Start fresh for each node

    # Check if node corresponds to a 't' in the DataFrame
    corresponding_t = wbdf[wbdf['t'] == f't{node_id}']
    if not corresponding_t.empty:
        m_value = corresponding_t['m'].values[0]  # Get the corresponding 'm' value
        #factor_name = input_to_factor_map.get(m_value, 'Unknown')
        factor_name = input_to_factor_map.get(m_value, 'Unknown')[:2]
        annotations.append(dict(x=node['x'], y=node['y'] + 0.05, text=factor_name, showarrow=False, font=dict(size=14, color="grey")))

    corresponding_t_bbdf = bbdf[bbdf['t'] == f't{node_id}']
    if not corresponding_t_bbdf.empty:
        value_down = f"{corresponding_t_bbdf['value'].values[0]:.3g}"
        annotations.append(dict(x=node['x'], y=node['y'] - 0.05, text=value_down, showarrow=False, font=dict(size=14, color="grey")))

    sample_count = parent_sample_counts.get(f't{node_id}', None)

    if (f't{node_id}' in new_tLdf['t'].values and parent_sample_counts[f't{node_id}'] > 0):
            annotations.append(dict(
            x=node['x'], y=node['y'] - 0.05,
            text=f"Samples: {sample_count}", showarrow=False, font=dict(size=14, color="black")
        ))


edge_trace = go.Scatter(
    x=edge_x, y=edge_y,
    line=dict(width=2, color='grey'),
    hoverinfo='none',
    mode='lines'
)

# Combine traces and update layout
fig = go.Figure(data=[edge_trace, node_trace])
fig.update_layout(
    title=f"Tree Regression Visualisation",
    showlegend=False,
    xaxis=dict(visible=False),
    yaxis=dict(visible=False),
    plot_bgcolor='white',
    margin = dict(r=250),
    annotations=annotations  # Add the annotations for symbols
)

# Display plot with updated layout and annotations
with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
    temp_html = f.name
    fig.write_html(temp_html)

webbrowser.open_new_tab('file://' + temp_html)
input("Press Enter to exit...")

#html_file_path = "tree_regression_visualisation.html"
#fig.write_html(html_file_path)

