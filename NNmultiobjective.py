## Multi objective optimisation with Pyomo and Keras

import pyomo.environ as pyo
solver = pyo.SolverFactory("gurobi")

import pyomo.environ as pyo 
import pandas as pd
import random as python_random
import tensorflow as tf
import keras as keras
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam
import numpy as np
seed = 31
tf.random.set_seed(seed)
np.random.seed(seed)
python_random.seed(seed)

df = pd.read_csv("C:/Users/Artemis/Documents/CSV.csv")

number_of_inputs = 22
number_of_outputs = 4
nodes_of_hidden_layer1 = 20
nodes_of_hidden_layer2 = 30
number_epochs = 100
threshold_down = 0.0215 # An output should be below this value
threshold_up = 0.025 # An output should be above this value
order_of_restricted_output = 2 # Order of restricted output (below a threshold) in the dataset (backwards)
order_of_optimised_output = 1 # Order of optimised output in the dataset (backwards)
threshold_down_norm = (threshold_down - df.iloc[:, -order_of_restricted_output].mean()) / (df.iloc[:, -order_of_restricted_output].std())

inputnames = df.columns[0:number_of_inputs]
outputnames = df.columns[-number_of_outputs:]

dfin = df[inputnames]
dfout = df[outputnames]

mean_dictin = {f"i{i+1}": value for i, value in enumerate(dfin.mean(axis=0))}
std_dictin = {f"i{i+1}": value for i, value in enumerate(dfin.std(axis=0))}
mean_dictout = {f"i{i+1}": value for i, value in enumerate(dfout.mean(axis=0))}
std_dictout = {f"i{i+1}": value for i, value in enumerate(dfout.std(axis=0))}


layer_sizes = [
    number_of_inputs,       # input layer
    nodes_of_hidden_layer1, # hidden 1
    nodes_of_hidden_layer2, # hidden 2
    number_of_outputs       # output layer
]

# Build dictionary automatically
nodes_by_layer = {
    i+1: list(range(1, size+1))
    for i, size in enumerate(layer_sizes)
}

nn = Sequential()
nn.add(Dense(units=nodes_of_hidden_layer1, input_dim=number_of_inputs, activation='relu', kernel_initializer='glorot_uniform', bias_initializer='zeros'))
nn.add(Dense(units=nodes_of_hidden_layer2,  activation='relu'))
nn.add(Dense(units=number_of_outputs))
nn.compile(optimizer=Adam(), loss='mae')


dfin = (dfin - dfin.mean()).divide(dfin.std())
dfout = (dfout - dfout.mean()).divide(dfout.std())

xnew = dfin.values
ynew = dfout.values
history = nn.fit(xnew, ynew, epochs=number_epochs, verbose = 1)

y_pred = nn.predict(xnew)
delta = abs(ynew - y_pred)
mae_1 = np.mean(delta)

optimal_weights = []
optimal_biases = []

for index, layer in enumerate(nn.layers, 1):
    layer_weights = layer.get_weights()[0]
    layer_biases = layer.get_weights()[1]
    optimal_weights.append(layer_weights)
    optimal_biases.append(layer_biases)


##Reverse Optimisation
num_nodes = max([w.shape[0] for w in optimal_weights] + [1])  # Maximum nodes in any layer
num_layers = len(optimal_weights) + 1
num_U = 100

scaled_lb = dfin.min()[inputnames].values
scaled_ub = dfin.max()[inputnames].values
        
# Create a Pyomo model
model = pyo.ConcreteModel()

# Sets
model.nodes = pyo.RangeSet(1, num_nodes)
model.layers = pyo.RangeSet(1, num_layers)
model.features = pyo.RangeSet(1, number_of_inputs)

valid_pairs = []
for l, nodes in nodes_by_layer.items():
    for i in nodes:
        valid_pairs.append((l,i))


model.valid_index = pyo.Set(initialize=valid_pairs, dimen=2)


model.x = pyo.Var(model.valid_index, domain=pyo.Reals)
model.U = pyo.Param(initialize=num_U)


W = {(l+1,i+1,ii+1): optimal_weights[l][i][ii] for l in range(num_layers-1) for i in range(optimal_weights[l].shape[0]) for ii in range(optimal_weights[l].shape[1])}
B = {(l+2,ii+1): optimal_biases[l][ii] for l in range(num_layers-1) for ii in range(len(optimal_biases[l]))}


model.s = pyo.Var(model.valid_index, domain=pyo.Binary)

# Constraints
def eq1_rule(model, l, ii):
    if (l <= num_layers - 2) and (l+1, ii) in model.valid_index:
        return sum(W[l,i,ii] * model.x[l, i] for i in nodes_by_layer[l]) + B[l+1,ii] <= model.x[l+1, ii]
    return pyo.Constraint.Skip
model.eq1 = pyo.Constraint(model.layers, model.nodes, rule=eq1_rule)

def eq2_rule(model, l, ii):
    if (l <= num_layers - 2) and (l+1, ii) in model.valid_index:
        return sum(W[l,i,ii] * model.x[l, i] for i in nodes_by_layer[l]) + B[l+1,ii] + model.U * (1 - model.s[l+1, ii]) >= model.x[l+1, ii]
    return pyo.Constraint.Skip
model.eq2 = pyo.Constraint(model.layers, model.nodes, rule=eq2_rule)

def eq3_rule(model, l, i):
    if l >= 2 and l <= num_layers -1 and (l, i) in model.valid_index:
        return model.x[l, i] <= model.U * model.s[l, i]
    return pyo.Constraint.Skip
model.eq3 = pyo.Constraint(model.layers, model.nodes, rule=eq3_rule)

def eq4_rule(model, l, ii):
    if l == num_layers  and (l, ii) in model.valid_index:
        return model.x[l, ii] == sum(W[l-1,i,ii]* model.x[l-1, i] for i in nodes_by_layer[l-1]) + + B[l,ii]
    return pyo.Constraint.Skip
model.eq4 = pyo.Constraint(model.layers, model.nodes, rule=eq4_rule)

def eq5_rule(model, l, i):
    if l <= num_layers - 1 and l > 1 and(l, i) in model.valid_index:
        return model.x[l, i] >= 0
    return pyo.Constraint.Skip
model.eq5 = pyo.Constraint(model.layers, model.nodes, rule=eq5_rule)

def eq8_rule(model):
    return model.x[num_layers,number_of_outputs + 1 - order_of_restricted_output ] <= threshold_down_norm
model.eq8 = pyo.Constraint(rule=eq8_rule)

def eq9_rule(model, l, i):
    if l == 1 and (l, i) in model.valid_index:
        return model.x[l, i] >= scaled_lb[i-1]
    return pyo.Constraint.Skip
model.eq9 = pyo.Constraint(model.layers, model.nodes, rule=eq9_rule)

def eq10_rule(model, l, i):
    if l == 1 and (l, i) in model.valid_index:
        return model.x[l, i] <= scaled_ub[i-1]
    return pyo.Constraint.Skip
model.eq10 = pyo.Constraint(model.layers, model.nodes, rule=eq10_rule)

# Objective
model.z = pyo.Objective(expr=model.x[num_layers, number_of_outputs + 1 - order_of_optimised_output], sense=pyo.maximize)


# Solve the model
solver = pyo.SolverFactory('gurobi')
solver.options['MIPGap'] = 0.00
solver.options['Threads'] = 32
results = solver.solve(model, tee=True)

# Extract results
v = []
for i in range(1, number_of_inputs + 1):   # 1-based indexing
    value_x = pyo.value(model.x[1, i])   # layer 1 instead of 0
    print(f'Optimized input i{i}: {value_x}')
    denormalized_value = value_x * std_dictin[f"i{i}"] + mean_dictin[f"i{i}"]
    v.append(denormalized_value)


print('Optimized inputs:', v)

import gopython
gopython.start('InputFileName', 'SecurityCode', 'ProcessName')
outputsf = []
inputsg = [v]


for input in inputsg:
    status, resultg = gopython.evaluate(input)
    outputsf.append(resultg)

#Print results 
print('Results:'+ str(outputsf))

gopython.stop()
