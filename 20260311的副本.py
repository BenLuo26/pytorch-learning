import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.family'] = 'Arial Unicode MS'  # Mac常用中文字体
# Windows 可以用 'SimHei' 或 'Microsoft YaHei'



marksheet={
    "hours":[1,2,3,4,5],
    "scores":[25,35,45,55,65]
}

df=pd.DataFrame(marksheet)
print(df)

x=torch.tensor(df["hours"].values,dtype=torch.float32).view((-1,1))#这里.value是接df["hours"]后而不是hours"直接接上
y=torch.tensor(df["scores"].values,dtype=torch.float32).view(-1,1)#dtype=datatype?
#这里一开始漏打.view(-1,1)导致无法运行，原来这个.view(-1,1)是用来自动调整数组形状使tensor能正常使用它

model=nn.Linear(1,1)

criterion = nn.MSELoss()

optimizer = optim.SGD(model.parameters(),lr=0.01)
epoch=2000#这里一开始设置100误差很大，到2000就基本很接近了，梯度不断下降，梯度就是离正确答案有多远，梯度越小就越接近正确答案

lost_list=[]

for i in range(epoch):

    y_pred = model(x)#其实这里一开始的w,b,y_pred都靠电脑自己去蒙，就像自己去靠着闻味道找东西，随机定方向然后发现远近，再逐步靠近发出味道的地方直到无限接近。

    loss = criterion(y_pred,y)

    optimizer.zero_grad()#清空梯度就像测完一次就把尺子放回初始位置，或者往山里走过一次后回到原来位置
    #可以这样理解，就像第一次没蒙对方向，就忘记那一次重新理清思绪再往这个方向走，否则沿着错误方向继续可能越来越错。

    loss.backward()

    optimizer.step()#优化w,b

    lost_list.append(loss.item())


print("训练完成")
print("w,b=",list(model.parameters()))
print(lost_list)

plt.scatter(x.numpy(),y.numpy())
plt.plot(x.numpy(),model(x).detach().numpy())#这里的model(x)就是y
plt.show()

plt.plot(lost_list)
plt.title("Loss curve")
plt.show()


