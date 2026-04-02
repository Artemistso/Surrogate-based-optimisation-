# %%
import gamspy as gp
from gamspy import Container, Set, Parameter , Equation, Model , Sum, Sense, Variable
import math
import numpy as np 
import pandas as pd
from collections import defaultdict
import random as python_random


df = pd.read_csv("C:/Users/Artemis/Documents/CSV.csv") # example input dataset, change to your path
inputnames = [col for col in df.columns if col not in ['Yield', 'ImpD_in_final_crystal']]
outputs = ['Yield'] 
outputD = ['ImpD_in_final_crystal']
output2 = ['ImpD_in_final_crystal','Yield']  # example output names, change to your output column names
level = df['ImpD_in_final_crystal'].mean()   # example threshold for impurity, change to your desired threshold
seed = 41

np.random.seed(seed)
python_random.seed(seed)
rng = np.random.RandomState(seed)


mae_xgb_errors =[]
mae_xgb_errorsD =[]
objective_values = []
validated_objective =[]
iteration_counts =[]
absolute_differences =[]

scaled_lb_dict = {input_name: value for input_name, value in zip(inputnames, df[inputnames].min(axis=0))}
scaled_ub_dict = {input_name: value for input_name, value in zip(inputnames, df[inputnames].max(axis=0))}
# %%
class XGBoostModel():
    '''XGBoost from Scratch
    '''
    
    def __init__(self, params, random_seed=seed):
        self.params = defaultdict(lambda: None, params)
        self.subsample = self.params['subsample'] \
            if self.params['subsample'] else 1.0
        self.learning_rate = self.params['learning_rate'] \
            if self.params['learning_rate'] else 0.3
        self.base_prediction = self.params['base_score'] \
            if self.params['base_score'] else 0.5
        self.max_depth = self.params['max_depth'] \
            if self.params['max_depth'] else 5
        self.rng = np.random.default_rng(seed=random_seed)
                
    def fit(self, X, y, objective, num_boost_round, verbose=False):
        current_predictions = self.base_prediction * np.ones(shape=y.shape)
        self.boosters = []
        for i in range(num_boost_round):
            gradients = objective.gradient(y, current_predictions)
            hessians = objective.hessian(y, current_predictions)
            sample_idxs = None if self.subsample == 1.0 \
                else self.rng.choice(len(y), 
                                     size=math.floor(self.subsample*len(y)), 
                                     replace=False)
            booster = TreeBooster(X, gradients, hessians, 
                                  self.params, self.max_depth, sample_idxs)
            current_predictions += self.learning_rate * booster.predict(X)
            self.boosters.append(booster)
            if verbose: 
                print(f'[{i}] train loss = {round(objective.loss(y, current_predictions),5)}')
            
    def predict(self, X):
        predictions = self.base_prediction + self.learning_rate * np.sum(
            [booster.predict(X) for booster in self.boosters], axis=0
        )
        return predictions
    
class TreeBooster():
 
    def __init__(self, X, g, h, params, max_depth, idxs=None):
        self.params = params
        self.max_depth = max_depth
        assert self.max_depth >= 0, 'max_depth must be nonnegative'
        self.min_child_weight = params['min_child_weight'] \
            if params['min_child_weight'] else 1.0
        self.reg_lambda = params['reg_lambda'] if params['reg_lambda'] else 1.0
        self.gamma = params['gamma'] if params['gamma'] else 0.0
        self.colsample_bynode = params['colsample_bynode'] \
            if params['colsample_bynode'] else 1.0
        if isinstance(g, pd.Series): g = g.values
        if isinstance(h, pd.Series): h = h.values
        if idxs is None: idxs = np.arange(len(g))
        self.X, self.g, self.h, self.idxs = X, g, h, idxs
        self.n, self.c = len(idxs), X.shape[1]
        self.value = -g[idxs].sum() / (h[idxs].sum() + self.reg_lambda) # Eq (5)
        self.value = np.round(self.value, 5)
        self.best_score_so_far = 0.
        if self.max_depth > 0:
            self._maybe_insert_child_nodes()

    def _maybe_insert_child_nodes(self):
        for i in range(self.c): self._find_better_split(i)
        if self.is_leaf: return
        x = self.X.values[self.idxs, self.split_feature_idx]
        left_idx = np.nonzero(x <= self.threshold)[0]
        right_idx = np.nonzero(x > self.threshold)[0]
        self.left = TreeBooster(self.X, self.g, self.h, self.params, 
                                self.max_depth - 1, self.idxs[left_idx])
        self.right = TreeBooster(self.X, self.g, self.h, self.params, 
                                 self.max_depth - 1, self.idxs[right_idx])

    @property
    def is_leaf(self): return self.best_score_so_far == 0.
    
    def _find_better_split(self, feature_idx):
        x = self.X.values[self.idxs, feature_idx]
        g, h = self.g[self.idxs], self.h[self.idxs]
        sort_idx = np.argsort(x)
        sort_g, sort_h, sort_x = g[sort_idx], h[sort_idx], x[sort_idx]
        sum_g, sum_h = g.sum(), h.sum()
        sum_g_right, sum_h_right = sum_g, sum_h
        sum_g_left, sum_h_left = 0., 0.

        for i in range(0, self.n - 1):
            g_i, h_i, x_i, x_i_next = sort_g[i], sort_h[i], sort_x[i], sort_x[i + 1]
            sum_g_left += g_i; sum_g_right -= g_i
            sum_h_left += h_i; sum_h_right -= h_i
            if sum_h_left < self.min_child_weight or x_i == x_i_next: continue
            if sum_h_right < self.min_child_weight: break

            gain = 0.5 * ((sum_g_left**2 / (sum_h_left + self.reg_lambda))
                            + (sum_g_right**2 / (sum_h_right + self.reg_lambda))
                            - (sum_g**2 / (sum_h + self.reg_lambda))
                            ) - self.gamma/2 # Eq(7) in the xgboost paper
            if gain > self.best_score_so_far: 
                self.split_feature_idx = feature_idx
                self.best_score_so_far = gain
                self.threshold = np.round((x_i + x_i_next) / 2, 5)
                
    def predict(self, X):
        return np.array([self._predict_row(row) for i, row in X.iterrows()])

    def _predict_row(self, row):
        if self.is_leaf: 
            return self.value
        child = self.left if row[self.split_feature_idx] <= self.threshold \
            else self.right
        return child._predict_row(row)
    
class SquaredErrorObjective():
    def loss(self, y, pred): return np.round(np.mean((y - pred)**2), 5)
    def gradient(self, y, pred): return np.round(pred - y, 5)
    def hessian(self, y, pred): return np.ones(len(y))

params = {
    'learning_rate': 0.1,
    #'subsample': 0.5,
    #'reg_lambda': 0.1,
    'gamma': 1,
    'base_score': 80.0,
   #'min_child_weight' : 80,
    'max_depth': 4,
    'tree_method': 'exact',
}

params2 = {
    'learning_rate': 0.3,
    'subsample': 0.7,
    #'reg_lambda': 0.01,
    'gamma': 0,
    'base_score': 0.01,
    #'min_child_weight' : 10,
    'max_depth': 4,
    'tree_method': 'exact',
}

num_boost_round = 60 

    
# %%
max_iterations = 50
iteration_count = 0
while iteration_count < max_iterations:
   
    dfout = df[outputs]
    dfoutD = df[outputD]
    dfin = df[inputnames]
    dfin = (dfin - dfin.min()).divide(dfin.max()-dfin.min())

    dfout = dfout.values.ravel()
    dfoutD = dfoutD.values.ravel()

    # train the from-scratch XGBoost model
    model_scratch = XGBoostModel(params, random_seed=seed)
    model_scratch.fit(dfin, dfout, SquaredErrorObjective(), num_boost_round)
    
    model_scratch_D = XGBoostModel(params2, random_seed=seed)
    model_scratch_D.fit(dfin, dfoutD, SquaredErrorObjective(), num_boost_round)

    y_pred = model_scratch.predict(dfin)
    y_predD = model_scratch_D.predict(dfin)
    delta = abs(dfout - y_pred)
    mae_1 = np.mean(delta)
    mae_xgb_errors.append(mae_1) #yield
    
    deltaD = abs(dfoutD - y_predD)
    mae_D = np.mean(deltaD)
    mae_xgb_errorsD.append(mae_D) #impurity D

    print(f'scratch score: {SquaredErrorObjective().loss(dfout, y_pred)}')# %%
    from collections import defaultdict
    
    def extract_feature_info(split_conditions):
        less_than_equal_features = defaultdict(set)
        greater_than_features = defaultdict(set)
        splitting_values = defaultdict(dict)

        for condition in split_conditions.split(" AND "):
            feature_idx, op, value = condition.split()
            feature_idx = int(feature_idx) + 1
            value = float(value)

            if op == "<=":
                less_than_equal_features[feature_idx].add(value)
            elif op == ">":
                greater_than_features[feature_idx].add(value)

        # Get the splitting values for each feature
        for feature_idx in less_than_equal_features:
            splitting_values[feature_idx]['<='] = min(less_than_equal_features[feature_idx])
        for feature_idx in greater_than_features:
            splitting_values[feature_idx]['>'] = max(greater_than_features[feature_idx])

        return less_than_equal_features, greater_than_features, splitting_values

    #  Function to extract tree information
    def extract_tree_info(tree):
     
        tree_info = []

        def traverse_tree(node, path_conditions=[]):
            if node.is_leaf:
                leaf_info = {
                    'Leaf Value': node.value,
                    'Split Conditions': " AND ".join(path_conditions)
                }
                tree_info.append(leaf_info)
            else:
                # Traverse left child with condition <=
                if node.left:
                    traverse_tree(node.left, path_conditions + [f"{node.split_feature_idx} <= {node.threshold}"])
                # Traverse right child with condition >
                if node.right:
                    traverse_tree(node.right, path_conditions + [f"{node.split_feature_idx} > {node.threshold}"])

        # Start traversing the tree from the root
        traverse_tree(tree)
        return tree_info

    # Initialize lists to store extracted information
    output_values_info = []
    lm_lt_info = []
    lm_g_info = []
    al_ml_t_info = []
    al_g_t_info = []
    
    
    output_values_infoD = []
    lm_lt_infoD = []
    lm_g_infoD = []
    al_ml_t_infoD = []
    al_g_t_infoD = []
    

    # Iterate through each booster in the trained model
    for i, booster in enumerate(model_scratch.boosters):
        # Extract information for each tree
        tree_info = extract_tree_info(booster)
    
        for j, leaf_info in enumerate(tree_info):
            # Append output values
            output_values_info.append([f'l{j+1}', f't{i+1}', leaf_info['Leaf Value']])
        
            # Extract feature information for each leaf
            less_than_equal_features, greater_than_features, splitting_values = extract_feature_info(leaf_info['Split Conditions'])
        
            # Append LM_LT and LM_G information
            for feature_idx, values in less_than_equal_features.items():
                lm_lt_info.append([f't{i+1}', f'l{j+1}', inputnames[feature_idx-1]])
        
            for feature_idx, values in greater_than_features.items():
                lm_g_info.append([f't{i+1}', f'l{j+1}', inputnames[feature_idx-1]])
        
            # Append AL_ML_T and AL_G_T information
            for feature_idx, values_dict in splitting_values.items():
                for op, value in values_dict.items():
                    if op == '<=':
                        al_ml_t_info.append([f't{i+1}', f'l{j+1}', inputnames[feature_idx-1], value])
                    elif op == '>':
                        al_g_t_info.append([f't{i+1}', f'l{j+1}', inputnames[feature_idx-1], value])
    
    for i, booster in enumerate(model_scratch_D.boosters):
        # Extract information for each tree
        tree_infoD= extract_tree_info(booster)
    
        for j, leaf_info in enumerate(tree_infoD):
            # Append output values
            output_values_infoD.append([f'l{j+1}', f't{i+1}', leaf_info['Leaf Value']])
        
            # Extract feature information for each leaf
            less_than_equal_featuresD, greater_than_featuresD, splitting_valuesD = extract_feature_info(leaf_info['Split Conditions'])
        
            # Append LM_LT and LM_G information
            for feature_idx, values in less_than_equal_featuresD.items():
                lm_lt_infoD.append([f't{i+1}', f'l{j+1}', inputnames[feature_idx-1]])
        
            for feature_idx, values in greater_than_featuresD.items():
                lm_g_infoD.append([f't{i+1}', f'l{j+1}', inputnames[feature_idx-1]])
        
            # Append AL_ML_T and AL_G_T information
            for feature_idx, values_dict in splitting_valuesD.items():
                for op, value in values_dict.items():
                    if op == '<=':
                        al_ml_t_infoD.append([f't{i+1}', f'l{j+1}', inputnames[feature_idx-1], value])
                    elif op == '>':
                        al_g_t_infoD.append([f't{i+1}', f'l{j+1}', inputnames[feature_idx-1], value])
                        
    iteration_count += 1
    iteration_counts.append(iteration_count)
    print('Iteration Count:')
    print(iteration_count)
   
# %%
    ##Reverse Optimisation##
    import math 
    num_trees = num_boost_round
    depth = params.get('max_depth', 5)  
    num_leaves = 2**depth
    num_U = 3
    num_IPD = params2.get('base_score',0.5)  
    num_IP = params.get('base_score', 0.5) 
    num_e = params.get('learning_rate', 0.3)  
    num_e2 = params2.get('learning_rate', 0.3) 
    num_objectives = 2

    ##################################Sets###################################################
    list_of_trees = ["t{}".format(i) for i in range(1, num_trees + 1)]
    list_of_leaves = ["l{}".format(i) for i in range(1, num_leaves + 1)]
    list_of_objectives = ["obj{}".format(i) for i in range(1, num_objectives + 1)]

    Co = Container()
    m = Set(Co, 'm', description='features', records = inputnames)
    t = Set(Co, 't', description='trees', records = list_of_trees)
    l = Set(Co, 'l', description='leaves', records = list_of_leaves)
    obj = Set(Co, 'obj', description='objectives', records = list_of_objectives)

    LEY = Set(Co, name = 'LEY', domain = [t,l,m], description=' Set of features that appear in leaf l of tree t in le condition ', records =lm_lt_info)
    GY = Set(Co, name = 'GY', domain = [t,l,m], description=' Set of features that appear in leaf l of tree t in g condition   ', records =lm_g_info)
    LED = Set(Co, name = 'LED', domain = [t,l,m], description=' Set of features that appear in leaf l of tree t in le condition ', records =lm_lt_infoD)
    GD = Set(Co, name = 'GD', domain = [t,l,m], description=' Set of features that appear in leaf l of tree t in g condition   ', records =lm_g_infoD)
    LE = Set(Co, name = 'LE', domain = [t,l,m,obj], description=' Set of features that appear in leaf l of tree t in le condition for objective obj' )
    G = Set(Co, name = 'G', domain = [t,l,m,obj], description=' Set of features that appear in leaf l of tree t in g condition for objective obj' )
    LE[t,l,m,'obj2'] = LEY[t,l,m]
    LE[t,l,m,'obj1'] = LED[t,l,m]
    G[t,l,m,'obj2'] = GY[t,l,m]
    G[t,l,m,'obj1'] = GD[t,l,m]

# %%
    ############################# Parameters ###############################################
        
    Al = Parameter(Co, "Al", domain = [t,l,m,obj])
    AG = Parameter(Co, "AG", domain = [t,l,m,obj])
    O = Parameter(Co, "O", domain = [l,t,obj])
    AlY = Parameter(Co, "AlY", domain = [t,l,m], records = al_ml_t_info)
    AGY = Parameter(Co, "AGY", domain = [t,l,m], records = al_g_t_info)
    OY = Parameter(Co, "OY", domain = [l,t], records = output_values_info)
    AlD = Parameter(Co, "AlD", domain = [t,l,m], records = al_ml_t_infoD)
    AGD = Parameter(Co, "AGD", domain = [t,l,m], records = al_g_t_infoD)
    OD = Parameter(Co, "OD", domain = [l,t], records = output_values_infoD)

    
    Al[t,l,m,'obj2'] = AlY[t,l,m]
    Al[t,l,m,'obj1'] = AlD[t,l,m]
    AG[t,l,m,'obj2'] = AGY[t,l,m]
    AG[t,l,m,'obj1'] = AGD[t,l,m]
    O[l,t,'obj2'] = OY[l,t]
    O[l,t,'obj1'] = OD[l,t]
    
    
    
   ####################### Variables ##############################
    x = Variable(Co, name = "x", domain = [m], type = 'positive')
    z = Variable(Co, name = "z", domain = [obj], type = 'free')
    z1 = Variable(Co, name = "z1", type = 'free')
    Y = Variable(Co, name = "Y", domain = [l,t,obj], type = 'binary')
    
    ##################### Equations ###############################

    eq1 = Equation(Co, 'eq1',domain = [m,l,t,obj])
    eq2 = Equation(Co, 'eq2',domain = [m,l,t,obj])
    eq3 = Equation(Co, 'eq3',domain = [t,obj])
    eq4 = Equation(Co, 'eq4')
    eq5 = Equation(Co,'eq5')
    eq6 = Equation(Co,'eq6')
    eq7 = Equation(Co,'eq7')
 
    
    eq1[m,l,t,obj].where[LE[t,l,m,obj]] = x[m] <= Al[t,l,m,obj].where[LE[t,l,m,obj]] + num_U*(1 - Y[l,t,obj])
    eq2[m,l,t,obj].where[G[t,l,m,obj]] = x[m] >= AG[t,l,m,obj].where[G[t,l,m,obj]] + 1e-5 - num_U*(1 - Y[l,t,obj])
    eq3[t,obj] = Sum(l,Y[l,t,obj]) == 1
    eq4[...] = z['obj2'] == num_IP + num_e*Sum((l,t),O[l,t,'obj2']*Y[l,t,'obj2'])
    eq5[...] = z['obj1'] == num_IPD + num_e2*Sum((l,t),O[l,t,'obj1']*Y[l,t,'obj1']) 
    eq6[...] = z['obj1'] <= level
    eq7[...] = z['obj2'] == z1 

    x.up[m] = 1
    x.lo[m] = 0
    Y.l[l,t,obj] = 1
    
    model = Model(container=Co,name = 'reverse', equations=[eq1,eq2,eq3,eq4,eq5,eq6,eq7],  problem='mip',sense=Sense.MAX, objective=z1)
    print(model.solve(options = gp.Options(relative_optimality_gap=0.0, threads=32, mip = 'gurobi' )))

    report = Parameter(container=Co, name="report", domain=[m])
    report2 = Parameter(container=Co, name="report2", domain=[obj])
    
    report[m] = x.l[m]
    report2[obj] = z.l[obj]
    

# %%
    v = []
    v1 = []
    opt_results = []
    for i_value in scaled_lb_dict.keys():
        if i_value in report.records['m'].values:
            value = report.records.loc[report.records['m'] == i_value, 'value'].values[0]
        else:
            value = 0
    
        denormalized_value = value * (scaled_ub_dict[i_value] - scaled_lb_dict[i_value]) + scaled_lb_dict[i_value]
        v.append(denormalized_value)
        v1.append(value)
        
    v1_df = pd.DataFrame([v1], columns = inputnames)
    
    for i_value in report2.records['obj'].values:
        value = report2.records.loc[report2.records['obj'] == i_value, 'value'].values[0]
        opt_results.append(value)
    
    print(opt_results)
    
# %%
    import gopython
    gopython.start('InputFileName', 'SecurityCode', 'ProcessName')

    outputsf = []
    inputs = [v]
    

    for input in inputs:
        status, result = gopython.evaluate(input)
        if result is not None and len(result) == len(output2):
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
    if outputsf: 
    # Add new sample to the dataset
        v_array = np.array(v)
        outputsf_flat = [item for sublist in outputsf for item in sublist]
        outputsf_array = np.array(outputsf_flat)
        new_sample = np.concatenate((v_array, outputsf_array))
        sample_data = [new_sample]
        sample_df = pd.DataFrame(sample_data, columns=inputnames + output2)
        df = pd.concat([df, sample_df], ignore_index = True )
        
        last_two_outputsf = outputsf_flat[-2:] ###change if all to the above
        validated_objective.extend([last_two_outputsf])
        obj_re = [opt_results[i] for i in range(len(opt_results))]
        objective_values.append(obj_re)
        abs_diff = [abs(opt_results[i] - last_two_outputsf[i]) for i in range(len(opt_results))]
        absolute_differences.append(abs_diff)
        
        objective_columns = [f"Model Objective Value ({name})" for name in output2]
        validated_columns = [f"Validated Objective Value ({name})" for name in output2]
        difference_columns = [f"Absolute Difference ({name})" for name in output2]

    # Initialize the data dictionary with base columns
        data = {
            'Iteration Count': iteration_counts,
            'MAE XGB Error Yield': mae_xgb_errors,
            'MAE XGB Error ImpD': mae_xgb_errorsD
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
        #iteration_data.to_csv('XGBloop-all.csv', index=False)
    else:
        print("No valid results to add to the dataset.")

# %%
max_index = df.iloc[:, -1].idxmax()
max_row = df.iloc[max_index]

# Print the final validated output
print("Final Validated Output:")
print(max_row)
  

