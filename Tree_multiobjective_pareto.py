# %%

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
import time

seeda = 96
np.random.seed(seeda)
python_random.seed(seeda)
rng = np.random.RandomState(seeda)

#######

df = pd.read_csv("C:/Users/Artemis/Documents/CSV.csv")
level = 0.021 # example threshold
df = df[df["PMI"] < 30].reset_index(drop=True)  

level1 = (level - df['ImpD_in_final_crystal'].min()) / (df['ImpD_in_final_crystal'].max() - df['ImpD_in_final_crystal'].min())

outputnames = ['Intermediate_Imp_in_final_crystal', 'ImpA_in_final_crystal', 'ImpD_in_final_crystal', 'Yield']
inputnames = [col for col in df.columns if col not in outputnames]
outputs = ['Yield']
outputsD = ['ImpD_in_final_crystal']
dfin = df[inputnames]
dfout = df[outputnames]

factors = ['m' + str(i+1) for i in range(len(inputnames))]
input_to_factor_map = {factors[i]: inputnames[i] for i in range(len(factors))}


#### Clustering #####
clusters = 50 

kmedoids = KMedoids(n_clusters=clusters, random_state=32).fit(dfin)
medoids =kmedoids.cluster_centers_
medoids2 = kmedoids.medoid_indices_

# Select the inputs and outputs based on the medoid indices
df_selected_inputs = df.loc[kmedoids.medoid_indices_, inputnames]
df_selected_outputs = df.loc[kmedoids.medoid_indices_, outputnames]

# Combine the inputs and outputs into a single DataFrame
df2 = pd.concat([df_selected_inputs, df_selected_outputs], axis=1).reset_index(drop=True)

mae_yield_errors =[]
mae_objD_errors =[]
objective_valueY = []
validated_objectiveY =[]
iteration_counts =[]
absolute_differenceY =[]
finalWm = []
finalWt = []
finalBval=[]
finalBt=[]
Samples4 = []
Samples5 = []
Samples6 = []
Samples7 = []
objectiveD = []
validated_objectiveD =[]
absolute_differenceD =[]
levels = []

scaled_lb_dict = {input_name: value for input_name, value in zip(inputnames, df[inputnames].min(axis=0))}
scaled_ub_dict = {input_name: value for input_name, value in zip(inputnames, df[inputnames].max(axis=0))}

max_iterations = 50
iteration_count = 0
while level > 0.0148:

    while iteration_count < max_iterations:
        dfusing = df2 
        counter = 0 
        while counter < 2 : 
            num_nodes = 7 
            num_features = 22
            num_responses = 2
            num_samples = dfusing['A1_Toluene_quantity_reactor_vol'].count()       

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
                for idx2,idx2_ in enumerate(t_temp.toList()):
                    t_temp2[ttt]=False
                    t_temp2[ttt].where[(gp.Ord(ttt) >=4*(idx1+1)) &(gp.Ord(ttt) <= 4*(idx1+1)+3)] = True 
            
                    for idx3 in t_temp2.toList():
                        anc[t,ttt].where[(anc[t,idx2_]) & (anc[idx2_,ttt])] = True
                    
            Right[t].where[(gp.math.mod(Ord(t),2) == 1 ) ] = True
            Left[t].where[(gp.math.mod(Ord(t),2) == 0)&(Ord(t)> 1)] = True

            for idx1,idx in enumerate(t_check.toList()):
                t_temp[tt]=False
                t_temp[tt].where[(gp.Ord(tt) >=2*(idx1+1)) &(gp.Ord(tt) <= 2*(idx1+1)+1)] = True 
                for idx2,idx2_ in enumerate(t_temp.toList()):
                    t_temp2[ttt]=False
                    t_temp2[ttt].where[(gp.Ord(ttt) >=4*(idx1+1)) &(gp.Ord(ttt) <= 4*(idx1+1)+3)] = True 
                    
                    for idx3 in t_temp2.toList():
                        path[t,ttt,d].where[(Tree[t,idx2_,d]) & (anc[idx2_,ttt]) & (anc[t,ttt])] = True
                        path[t,tt,d].where[Tree[t,tt,d]] = True   
            end_time = time.time()
    
            execution_time = end_time - start_time
            print(f"execution_time: {execution_time} seconds")

            factors = ['m' + str(i+1) for i in range(len(inputnames))]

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
            ee[m] = 0.00012

            C = Variable(Co, name = "C", domain = [m,t,r], type = 'free')
            C1 = Variable(Co, name = "C1", domain = [m,mm,t,r], type = 'free')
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
            eq8 = Equation(Co,'eq8',domain = [s,t,r])
            eq9 = Equation(Co,'eq9',domain = [s,t])
            eq10 = Equation(Co, 'eq10',domain = [t])
            eq11 = Equation(Co, 'eq11',domain = [s])
            eq12 = Equation(Co, 'eq12')
            eq13 = Equation(Co, 'eq13')
            eq14 = Equation(Co, 'eq14')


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
            eq12[...] = z == Sum(gp.Domain(r,s),Df[s,r])/gp.Card(s) 
            eq13[...] = MAEYIELD == Sum(s,Df[s,'r1'])/gp.Card(s)
            eq14[...] = MAEImpD == Sum(s,Df[s,'r2'])/gp.Card(s)

            Pd.up[s,t,r] = 1.4

        
            if counter == 1:
                tlimit = 250
    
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

                model = Model(Co,'tree_SU', equations=[eq1,eq2,eq3,eq4,eq5,eq6,eq7,eq8,eq9,eq10,eq11,eq12,eq13,eq14],  problem=gp.Problem.MIP,sense=Sense.MIN, objective=z)
                print(model.solve(options = gp.Options(relative_optimality_gap=0.0, threads=32, mip = 'gurobi', time_limit=tlimit), output = sys.stdout, solver='gurobi', solver_options={"mipstart": 1}))
                print('Yield MAE', MAEYIELD.records)
                print('ImpD MAE', MAEImpD.records)

            
        
            if counter ==0 : 
                tlimit = 600
                model = Model(Co,'tree_SU', equations=[eq1,eq2,eq3,eq4,eq5,eq6,eq7,eq8,eq9,eq10,eq11,eq12,eq13,eq14],  problem=gp.Problem.MIP,sense=Sense.MIN, objective=z)
                print(model.solve(options = gp.Options(relative_optimality_gap=0.0, threads=32, mip = 'gurobi', time_limit=tlimit), output=sys.stdout, solver = 'gurobi'))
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

                print(Wb.records)

                C1P0 = Parameter(Co, 'C1P0', domain = [m,mm,t,r])
                CP0 = Parameter(Co, 'CP0', domain = [m,t,r])
                IP0 = Parameter(Co, 'IP0', domain = [t,r])
                            
            dfusing = df
            counter +=1 

        BP = Parameter(Co, 'BP', domain = [t])
        C1P = Parameter(Co, 'C1P', domain = [m,mm,t,r])
        CP = Parameter(Co, 'CP', domain = [m,t,r])
        YP = Parameter(Co, 'YP', domain = [t])
        WP = Parameter(Co, 'WP', domain = [m,t])
        IP = Parameter(Co, 'IP', domain = [t,r])
        FmaeY = Parameter(Co, 'FmaeY')
        FmaeY[...] = MAEYIELD.l
        FmaeImpD = Parameter(Co, 'FmaeImpD')
        FmaeImpD[...] = MAEImpD.l

        ffyield1= FmaeY.records
        ffyield2= ffyield1['value'].iloc[0]
        mae_yield_errors.append(ffyield2)
        ffD1 = FmaeImpD.records
        ffD2 = ffD1['value'].iloc[0]
        mae_objD_errors.append(ffD2)

        E4 = Parameter(Co, 'E4', domain = [s])
        E5 = Parameter(Co, 'E5', domain = [s])
        E6 = Parameter(Co, 'E6', domain = [s])
        E7 = Parameter(Co, 'E7', domain = [s])


        E4[s] = E.l[s,'t4']
        E5[s] = E.l[s,'t5']
        E6[s] = E.l[s,'t6']
        E7[s] = E.l[s,'t7'] 

        if E4.records is not None:
            E4py = E4.records
            Samples4.append(len(E4py))
        else:
            Samples4.append(0)
        
        if E5. records is not None:
            E5py = E5.records
            Samples5.append(len(E5py))
        else:
            Samples5.append(0)

        if E6.records is not None:
            E6py = E6.records
            Samples6.append(len(E6py))
        else:
            Samples6.append(0)
        
        if E7.records is not None:
            E7py = E7.records
            Samples7.append(len(E7py))
        else:
            Samples7.append(0)

        WP[m,t] = W.l[m,t]
        BP[t] = B.l[t]
        YP[t] = Y.l[t]
        CP[m,t,r] = C.l[m,t,r]
        C1P[m,mm,t,r] = C1.l[m,mm,t,r]
        IP[t,r] = I.l[t,r]

        finalW1 = WP.records
        finalW2 = finalW1['m']
        finalW3 = finalW1['t']
        finalWm.append(finalW2)
        finalWt.append(finalW3)

        finalB1 = BP.records
        finalB3 = finalB1['value']
        finalB2 = finalB1['t']
        finalBval.append(finalB3)
        finalBt.append(finalB2)

        EF = Variable(Co, name = "EF", domain = [t], type = 'binary')
        OPT= Variable(Co, name = "OPT", domain = [m], type = 'positive')
        Res = Variable(Co, name = "Res", domain = [t,r], type = 'free')
        Zr = Variable(Co, name = "Zr", type = 'free')
        Zr2 = Variable(Co, name = "Zr2", type = 'free')

        rev_eq = Equation(Co, 'rev_eq',domain = [tt,t])
        rev_eq1= Equation(Co, 'rev_eq1',domain = [tt,t])
        rev_eq2= Equation(Co, 'rev_eq2',domain = [t,r])
        rev_eq3= Equation(Co, 'rev_eq3')
        rev_eq4 = Equation(Co,'rev_eq4',domain = [t])
        rev_eq5 = Equation(Co,'rev_eq5') #objective function 
        rev_eq6 = Equation(Co,'rev_eq6') # constraint 
        rev_eq7 = Equation(Co,'rev_eq7') # constraint 
        
        rev_eq[t,tt].where[tB[tt]&tL[t]&path[tt,t,'left']] = gp.Sum(m,WP[m,tt]*(OPT[m]+ee[m]))+0.0001<= BP[tt] + bigM*(1-EF[t])
        rev_eq1[t,tt].where[tB[tt]&tL[t]&path[tt,t,'right']] = gp.Sum(m,WP[m,tt]*OPT[m])>= BP[tt] - bigM*(1-EF[t])

        rev_eq2[t,r] = Res[t,r] == gp.Sum(m,CP[m,t,r]*OPT[m]) + gp.Sum(gp.Domain(m,mm).where[gp.Ord(m) == gp.Ord(mm)],C1P[m,mm,t,r]*OPT[m]*OPT[mm]) + IP[t,r]
        rev_eq3[...] = gp.Sum(t,EF[t]) == 1
        rev_eq5[...] = Zr == gp.Sum(t,Res[t,'r1']*EF[t]) 
        rev_eq6[...] = Zr2 <= level1
        rev_eq7[...] = Zr2 == gp.Sum(t,Res[t,'r2']*EF[t])
        rev_eq4[t] = EF[t] <= YP[t] 

        OPT.lo[m] = 0 
        OPT.up[m] = 1

        model2 = Model(Co,'tree_reverse', equations=[rev_eq,rev_eq1,rev_eq2,rev_eq3,rev_eq4,rev_eq5,rev_eq6,rev_eq7],  problem=gp.Problem.MINLP,sense=Sense.MAX, objective=Zr)

        print(model2.solve(options = gp.Options(relative_optimality_gap=0.0, threads=32, minlp = 'gurobi')))

        report = Parameter(container=Co, name="report", domain=[m])
        report2 = Parameter(container=Co, name="report2")
        report[m] = OPT.l[m]
        report2[...] = Zr2.l 
        objD = report2.records
        objD2 = objD['value'].iloc[0]
        dfoutD2 = df['ImpD_in_final_crystal']
        objD3 =  objD2*(dfoutD2.max() - dfoutD2.min()) + dfoutD2.min()
        objectiveD.append(objD3)

        # %%
        v = []
        opt_results = []
        for i_value in scaled_lb_dict.keys():
            factor_name = list(input_to_factor_map.keys())[list(input_to_factor_map.values()).index(i_value)]
            if factor_name in report.records['m'].values:
                value = report.records.loc[report.records['m'] == factor_name, 'value'].values[0]
            else:
                value = 0
        
        # Denormalize the value
            denormalized_value = value * (scaled_ub_dict[i_value] - scaled_lb_dict[i_value]) + scaled_lb_dict[i_value]
            v.append(denormalized_value)

        import gopython
        gopython.start('InputFileName', 'SecurityCode', 'ProcessName')

        outputsf = []
        inputs = [v]

        for input in inputs:
            status, result = gopython.evaluate(input)
            if result is not None and len(result) == len(outputnames):
                outputsf.append(result)
            else:
                print(f"No valid result for input: {input}. Skipping this input and incrementing seed.")
                seeda += 1
                continue

        print('Results:'+ str(outputsf))
        gopython.stop()

        v_array = np.array(v)
        outputsf_flat = [item for sublist in outputsf for item in sublist]
        outputsf_array = np.array(outputsf_flat)
        new_sample = np.concatenate((v_array, outputsf_array))
        sample_data = [new_sample]
        sample_df = pd.DataFrame(sample_data, columns=inputnames + outputnames)
        df2 = pd.concat([df2, sample_df], ignore_index = True )
        df = pd.concat([df, sample_df], ignore_index = True )
        
        validated_objectiveY.append(outputsf_array[-1])
        dfoutY=df['Yield']
        Yieldobj = model2.objective_value*(dfoutY.max() - dfoutY.min()) + dfoutY.min()
        
        objective_valueY.append(Yieldobj)
        abs_diff = abs(Yieldobj - outputsf_array[-1])
        absolute_differenceY.append(abs_diff)

        validated_objectiveD.append(outputsf_array[-2])
        abs_diff2 = abs(objD3 - outputsf_array[-2])
        absolute_differenceD.append(abs_diff2)

        iteration_count += 1
        iteration_counts.append(iteration_count)
        print('Iteration Count:')
        print(iteration_count)


        levels.append(level)

        iteration_data = pd.DataFrame({
        'Level': levels, 
        'Iteration Count': iteration_counts,
        'MAEyield': mae_yield_errors,
        'MAE ImpD': mae_objD_errors,
        'Yield Objective Value': objective_valueY,
        'Validated Yield': validated_objectiveY,
        'Absolute Difference Yield': absolute_differenceY,
        'ImpD Objective Value': objectiveD,
        'Validated ImpD': validated_objectiveD,
        'Absolute Difference ImpD': absolute_differenceD,
        'Final Wm': finalWm,
        'Final Wt': finalWt,
        'FinalBt':finalBt,
        'FinalBval':finalBval,
        'Samples 4': Samples4,
        'Samples 5': Samples5,
        'Samples 6': Samples6,
        'Samples 7': Samples7,
        })

        # Save the DataFrame to a CSV file
        #iteration_data.to_csv('TreeloopCLmultipareto.csv', index=False)
    
    print(level)
    level = level - 0.0005
    level1 = (level - df['ImpD_in_final_crystal'].min()) / (df['ImpD_in_final_crystal'].max() - df['ImpD_in_final_crystal'].min())
    iteration_count = 0 

# %%
max_index = df.iloc[:, -1].idxmax()
max_row = df.iloc[max_index]

# Print the final validated output
print("Final Validated Output:")
print(max_row)


