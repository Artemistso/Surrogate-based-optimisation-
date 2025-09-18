# In[1]:

# Import data and train nn 

import gamspy as gp
from gamspy import Container, Set, Parameter , Equation, Model , Sum, Sense, Variable
import pandas as pd
import time

import tensorflow as tf
import keras as keras
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
import numpy as np
import random as python_random

#Data
columns = ['A1_Toluene_quantity_reactor_vol','A2_Reactant_quantity_reactor_wt','A3_temperature_during_reactant_addition_degC','A4_reactant_addition_time_h','B1_Main_reaction_temperature_degC','B2_Main_reaction_duration_h','B3_Solvent_quantity_for_workup_vol','B4_Temperature_of_solvent_addition_and_stir_degC','B5_Water_wash_stir_time_hr','C1_Temperature_for_toluene_wash_degC','C2_Toluene_quantity_for_toluene_wash_vol','C3_Duration_for_toluene_wash_h','D1_Temperature_pTSA_addition_seed_addition_degC','D2_Total_wts_of_pure_pTSA_in_pTSA_solution','D3_Quantity_of_water_in_pTSA_solution_vol','D4_Quantity_of_pTSA_solution_added_before_seeding_wt','D5_Total_antisolvent_addition_time_including_hold_time_h','D6_T_isolation','D7_Duration_of_last_cooling_ramp_h','D8_Isolation_hold_time_h','E1_Initial_water_mass_fraction_in_reactor_w_w','E2_Reactor_impeller_rotational_speed_rpm','Intermediate_Imp_in_final_crystal','ImpA_in_final_crystal','ImpD_in_final_crystal','Yield']
df = pd.read_csv("C:/Users/Artemis/Documents/API_GSK.csv",usecols=columns) # dataset 1 
#df = pd.read_csv("C:/Users/Artemis/OneDrive - University College London/Documents/Python Scripts/gproms_simulation_results.csv",usecols=columns) #250 lhs 
#df = pd.read_csv("C:/Users/Artemis/OneDrive - University College London/Documents/Python Scripts/gproms_simulation_results-all.csv",usecols=columns) #1000 lhs
inputnames = ['A1_Toluene_quantity_reactor_vol','A2_Reactant_quantity_reactor_wt','A3_temperature_during_reactant_addition_degC','A4_reactant_addition_time_h','B1_Main_reaction_temperature_degC','B2_Main_reaction_duration_h','B3_Solvent_quantity_for_workup_vol','B4_Temperature_of_solvent_addition_and_stir_degC','B5_Water_wash_stir_time_hr','C1_Temperature_for_toluene_wash_degC','C2_Toluene_quantity_for_toluene_wash_vol','C3_Duration_for_toluene_wash_h','D1_Temperature_pTSA_addition_seed_addition_degC','D2_Total_wts_of_pure_pTSA_in_pTSA_solution','D3_Quantity_of_water_in_pTSA_solution_vol','D4_Quantity_of_pTSA_solution_added_before_seeding_wt','D5_Total_antisolvent_addition_time_including_hold_time_h','D6_T_isolation','D7_Duration_of_last_cooling_ramp_h','D8_Isolation_hold_time_h','E1_Initial_water_mass_fraction_in_reactor_w_w','E2_Reactor_impeller_rotational_speed_rpm']
outputs = ['Intermediate_Imp_in_final_crystal','ImpA_in_final_crystal','ImpD_in_final_crystal','Yield']
#
outputsD = ['ImpD_in_final_crystal']
dfout = df[outputs]
dfouD = df[outputsD]
dfin = df[inputnames]

level = 0.015

level1 = (level - dfouD.mean().iloc[0]) / dfouD.std().iloc[0]


mean_dictin = {f"i{i+1}": value for i, value in enumerate(dfin.mean(axis=0))}
std_dictin = {f"i{i+1}": value for i, value in enumerate(dfin.std(axis=0))}
mean_dictout = {f"i{i+1}": value for i, value in enumerate(dfout.mean(axis=0))}
std_dictout = {f"i{i+1}": value for i, value in enumerate(dfout.std(axis=0))}
#print(mean_dictout)
mae_nn_errors =[]
objective_values = []
validated_objective =[]
iteration_counts =[]
absolute_differences =[]
levels = []

seed = 56

# In[1]:
time_start = time.time()
max_iterations = 15
iteration_count = 0
while level > 0.0108:

    while iteration_count < max_iterations:

        
        tf.random.set_seed(seed)
        np.random.seed(seed)
        python_random.seed(seed)
        # create our Keras Sequential model
        nn = Sequential(name='API_GSK')
        nn.add(Dense(units=20, input_dim=len(inputnames), activation='relu', kernel_initializer='glorot_uniform', bias_initializer='zeros'))
        nn.add(Dense(units=30,  activation='relu'))
        nn.add(Dense(units=len(outputs)))
        nn.compile(optimizer=Adam(), loss='mae')

        dfin = df[inputnames]
        dfout = df[outputs]

        #dfin = (dfin - lower_bounds) / (upper_bounds - lower_bounds)
        #dfin = (dfin - dfin.min()).divide(dfin.max()-dfin.min())
        #dfout = (dfout - dfout.min()).divide(dfout.max()-dfout.min())

        dfin = (dfin - dfin.mean()).divide(dfin.std())
        dfout = (dfout - dfout.mean()).divide(dfout.std())

        # capture the minimum and maximum values of the scaled inputs to not use the model outside the valid range
        scaled_lb = dfin.min()[inputnames].values
        scaled_ub = dfin.max()[inputnames].values
        #print(scaled_lb)
        #print(scaled_ub)

        xnew = dfin.values
        ynew = dfout.values
        history = nn.fit(xnew, ynew, epochs=1000, verbose = 0 )

        y_pred = nn.predict(xnew)
        delta = abs(ynew - y_pred)
        mae_1 = np.mean(delta)
        mae_nn_errors.append(mae_1)
        
        print(' Absolute general error: {:.2f}'.format(mae_1))

        optimal_weights = []
        optimal_biases = []

        for index, layer in enumerate(nn.layers, 1):
            layer_weights = layer.get_weights()[0]
            layer_biases = layer.get_weights()[1]
            optimal_weights.append(layer_weights)
            optimal_biases.append(layer_biases)

        optimal_weights_1 = optimal_weights[0] 
        optimal_weights_2 = optimal_weights[1] 
        optimal_weights_3 = optimal_weights[2] 
        optimal_biases_1 = optimal_biases[0]
        optimal_biases_2 = optimal_biases[1]
        optimal_biases_3 = optimal_biases[2]

    ##Reverse Optimisation
        num_nodes = 40 
        num_layers = 4 
        num_U = 100 ####
        num_N0 = 22
        

        #Sets
        list_of_nodes = ["i{}".format(i) for i in range(1, num_nodes + 1)]
        list_of_layers = ["l{}".format(i) for i in range(1, num_layers + 1)]

        Co = Container()
        m = Set(Co, 'm', description='features', records = inputnames)
        i = Set(Co, 'i', description='nodes', records = list_of_nodes)
        l = Set(Co, 'l', description='layers', records = list_of_layers)
        Dil = Set(Co, name = 'dil', domain = [i,l], description='set of nodes i that belong to layer l ')

        Dil[i,l] = False
        Dil[i,l].where[(gp.Ord(l)== 1) & (gp.Ord(i)<=22)] = True
        Dil[i,l].where[(gp.Ord(l)== 2) & (gp.Ord(i)<=20)] = True
        Dil[i,l].where[(gp.Ord(l)== 3) & (gp.Ord(i)<=30)] = True
        Dil[i,l].where[(gp.Ord(l)== 4) & (gp.Ord(i)<=4)] = True

        ii = gp.Alias(Co, name = "ii", alias_with = i)

    ##parameters
        U = Parameter(Co, "U", records = num_U)
        N0 = Parameter(Co, "N0", records = num_N0)

        recordslbin =[]
        recordsubin = []

        for k, element in enumerate(scaled_lb):
            i_label = f"i{k+1}"
            recordslbin.append([i_label, element])
        for k, element in enumerate(scaled_ub):
            i_label = f"i{k+1}"
            recordsubin.append([i_label, element])
        
        #print(recordslbin)
        #print(recordsubin)
        
        LBIN = Parameter(Co,name = 'LBIN', domain = [i],records = recordslbin)
        UBIN = Parameter(Co,name = 'UBIN', domain = [i], records = recordsubin)
        w = Parameter(Co, name = "w", domain = [l,i,ii], description = "Weight of layer l from node i to node i")  
        b = Parameter(Co, name = "b", domain = [l,i], description = "Bias for layer l in node i")

        recordsw1 = []
        recordsw2 = []
        recordsw3 = []
        recordsb1 = []
        recordsb2 = []
        recordsb3 = []


        for k, row in enumerate(optimal_weights_1):
            i_label = f"i{k+1}"
            for j, element in enumerate(row):
                ii_label = f"i{j+1}"
                recordsw1.append([i_label, ii_label, element])
        for k, row in enumerate(optimal_weights_2):
            i_label = f"i{k+1}"
            for j, element in enumerate(row):
                ii_label = f"i{j+1}"
                recordsw2.append([i_label, ii_label, element])
        for k, row in enumerate(optimal_weights_3):
            i_label = f"i{k+1}"
            for j, element in enumerate(row):
                ii_label = f"i{j+1}"
                recordsw3.append([i_label, ii_label, element])
        for k, element in enumerate(optimal_biases_1):
            i_label = f"i{k+1}"
            recordsb1.append([i_label, element])
        for k, element in enumerate(optimal_biases_2):
            i_label = f"i{k+1}"
            recordsb2.append([i_label, element])
        for k, element in enumerate(optimal_biases_3):
            i_label = f"i{k+1}"
            recordsb3.append([i_label, element])




        w1 = Parameter(Co, name = "w1", domain = [i,ii], description = "Weight of layer 1 from node i to node i", records = recordsw1)
        w2 = Parameter(Co, name = "w2", domain = [i,ii], description = "Weight of layer 2 from node i to node i", records = recordsw2)
        w3 = Parameter(Co, name = "w3", domain = [i,ii], description = "Weight of layer 3 from node i to node i", records = recordsw3)

        b1 = Parameter(Co, name = "b1", domain = [i], description = "Biases of layer 2", records = recordsb1)
        b2 = Parameter(Co, name = "b2", domain = [i], description = "Biases of layer 3", records = recordsb2)
        b3 = Parameter(Co, name = "b3", domain = [i], description = "Biases of layer 4", records = recordsb3)



        w['l1',i,ii] = w1[i,ii]
        w['l2',i,ii] = w2[i,ii]
        w['l3',i,ii] = w3[i,ii]
        b['l2',i] = b1[i]
        b['l3',i] = b2[i]
        b['l4',i] = b3[i]

    ##Variables 
        x = Variable(Co, name = "x", domain = [l,i], type = 'free')
        s = Variable(Co,'s', type ='binary',domain = [l,i])
        y = Variable(Co, 'y', type = 'binary',domain=[m])

    ##Equations
        eq1 = Equation(Co, 'eq1',domain = [l,ii])
        eq1[l,ii].where[(gp.Ord(l)<=gp.Card(l)-2) & Dil[ii,l.lead(1,'linear')]] = Sum(i.where[Dil[i,l]], w[l,i,ii]*x[l,i]) + b[l.lead(1, 'linear'),ii] <= x[l.lead(1, 'linear'),ii]

        eq2 = Equation(Co, 'eq2',domain = [l,ii])
        eq2[l,ii].where[(gp.Ord(l)<=num_layers-2) & Dil[ii,l.lead(1,'linear')]] = Sum(i.where[Dil[i,l]], w[l,i,ii]*x[l,i]) + b[l.lead(1,'linear'),ii] + U*(1-s[l.lead(1,'linear'),ii])>= x[l.lead(1,'linear'),ii]

        eq3 = Equation(Co, 'eq3',domain = [l,i])
        eq3[l,i].where[(gp.Ord(l)>=2) & Dil[i,l] & (gp.Ord(l)<=gp.Card(l)-1)] = x[l,i] <= U*s[l,i]

        eq4 = Equation(Co, 'eq4',domain = [l,ii])
        eq4[l,ii].where[(gp.Ord(l)==num_layers) & Dil[ii,l]] = x[l,ii] == Sum(i.where[Dil[i,l.lag(1,'linear')]], w[l.lag(1,'linear'),i,ii]*x[l.lag(1,'linear'),i]) +  b[l,ii]

        eq5 = Equation(Co, 'eq5',domain = [l,i])
        eq5[l,i].where[(gp.Ord(l)<=num_layers-1) & Dil[i,l] & (gp.Ord(l)>1)]= x[l,i] >= 0 

        eq8 = Equation(Co, 'eq8')
        eq8[...] = Sum(gp.Domain(l,i).where[(gp.Ord(i)== 3) & (gp.Ord(l)== 4)],x[l,i]) <= level1 

        z = Sum(gp.Domain(l,i).where[(gp.Ord(i)== 4) & (gp.Ord(l)== 4)],x[l,i])
        x.lo['l1',i] = LBIN[i]
        x.up['l1',i] = UBIN[i]

        model = Model(container=Co,name = 'reverse', equations=Co.getEquations(),  problem='mip',sense=Sense.MAX, objective=z)
    #model.solve(options=gp.Options(relative_optimality_gap=0.01,time_limit=1800, threads =32, mip = 'gurobi'), output=sys.stdout, create_log_file=True)
        print(model.solve(options = gp.Options(relative_optimality_gap=0.00, threads=32, mip = 'gurobi' )))

        #tr_objective_value = 
        #objective_values.append(model.objective_value)
    # In[1]:
    #pd.set_option('display.max_rows', None)  # Set to None for unlimited rows
    #pd.set_option('display.max_columns', None)  # Set to None for unlimited columns
        report = Parameter(container=Co, name="report", domain=[i])
        report2 = Parameter(container=Co, name="report2", domain=[i])
        model.solve()
        report[i] = x.l['l1',i]
        report2[i] = x.l['l4',i]
        print(report2.records)

    # %%

        v = []
        opt_results = []
        for i_value in mean_dictin.keys():
            if i_value in report.records['i'].values:
                value = report.records.loc[report.records['i'] == i_value, 'value'].values[0]
            else:
                value = 0
            denormalized_value = value * std_dictin[i_value] + mean_dictin[i_value]

            v.append(denormalized_value)

        for i_value in mean_dictout.keys():
            if i_value in report2.records['i'].values:
                value = report2.records.loc[report2.records['i'] == i_value, 'value'].values[0]
            else:
                value = 0
            denormalized_value_outputs = value * std_dictout[i_value] + mean_dictout[i_value]
        
            opt_results.append(denormalized_value_outputs)
            
        print(opt_results)

    # %%
        import gopython
        gopython.start('Zejula_INTERFACE_STAGE_GSA', 'Zejula_INTERFACE_STAGE_GSA4','Zejula_INTERFACE_STAGE_GSA')

        outputsf = []
        inputs = [v]
        

        for input in inputs:
            status, result = gopython.evaluate(input)
            if result is not None and len(result) == len(columns) - len(input):
                outputsf.append(result)
            else:
                print(f"No valid result for input: {input}. Skipping this input and incrementing seed.")
                seed += 1
                continue

    #Print results 
        print('Results:'+ str(outputsf))

    #Stop
        gopython.stop()
        
    # %%
        # Add new sample to the dataset
        if outputsf: 
            v_array = np.array(v)
            outputsf_flat = [item for sublist in outputsf for item in sublist]
            outputsf_array = np.array(outputsf_flat)
            new_sample = np.concatenate((v_array, outputsf_array))
            sample_data = [new_sample]
            sample_df = pd.DataFrame(sample_data, columns=columns)
            df = pd.concat([df, sample_df], ignore_index = True )
            #df.to_csv('updated_dataset-nnpareto.csv', index=False)
            #print(df)
            #validated_objective.append(outputsf_array[-1])
            validated_objective.extend(outputsf)

            abs_diff = [abs(opt_results[i] - outputsf_array[i]) for i in range(len(opt_results))]
            obj_re = [opt_results[i] for i in range(len(opt_results))]
            absolute_differences.append(abs_diff)
            objective_values.append(obj_re)

            objective_columns = [f"Model Objective Value ({name})" for name in outputs]
            validated_columns = [f"Validated Objective Value ({name})" for name in outputs]
            difference_columns = [f"Absolute Difference ({name})" for name in outputs]

            iteration_count += 1
            iteration_counts.append(iteration_count)
            print('Iteration Count:')
            print(iteration_count)
            levels.append(level)
            print('TIME ELAPSED:')  
            print(time.time() - time_start)

        # Initialize the data dictionary with base columns
            data = {
                'Level': levels,
                'Iteration Count': iteration_counts,
                'MAE NN Error': mae_nn_errors
            }

        # Add columns for each output result
            for i, col_name in enumerate(objective_columns):
                data[col_name] = [opt[i] for opt in objective_values]

            for i, col_name in enumerate(validated_columns):
                data[col_name] = [val[i] for val in validated_objective]

            for i, col_name in enumerate(difference_columns):
                data[col_name] = [diff[i] for diff in absolute_differences]

            iteration_data = pd.DataFrame(data)

            # Save the DataFrame to a CSV file
            #iteration_data.to_csv('iteration_NNpareto.csv', index=False)
        else:
            print("No valid results to add to the dataset.")
    
    print(level)
    level = level - 0.001
    level1 = (level - dfouD.mean().iloc[0]) / dfouD.std().iloc[0]
    print(level)
    iteration_count = 0 
    
# %%
max_index = df.iloc[:, -1].idxmax()
max_row = df.iloc[max_index]

# Print the final validated output
print("Final Validated Output:")
print(max_row)