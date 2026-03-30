import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib import rcParams

# 设置中文字体
rcParams['font.family'] = 'Arial Unicode MS'  # Mac常用中文字体
# Windows 可以用 'SimHei' 或 'Microsoft YaHei'
#第一步：输入相关数据，利用df制作表格
marksheet={
    "hours":[1,2,3,4,5],
    "scores":[25,40,55,70,85]

}

df=pd.DataFrame(marksheet)
print(df)

#第二步，把df数据转化为张量

x=torch.tensor(df["hours"].values,dtype=torch.float32).view(-1,1)#注意这里新增了一个view(-1,1)
y=torch.tensor(df["scores"].values,dtype=torch.float32).view(-1,1)

#1.定义模型
model=nn.Linear(1,1)#in_feature，out_feature分别是什么意思？
#这句话的意思是，创建一个1输入，1输出的线性模型，内部制动创建权重w，偏置b
#本质还是y=wx+b,只是不用再写w,b了

#2.定义损失函数
criterion = nn.MSELoss()#MSE=mean square error，均方误差的缩写
#原先是loss=((y_pred-y)**2),mean(),现在这样，功能一样只是封装好了

#3.定义优化器
optimizer = optim.SGD(model.parameters(),lr=0.01)
#model.parameter()就是模型内部所有需要训练的参数，也就是w,b，取代原先的w -=lr*w.grad,b -=lr*b.grad
epoch=1800#训练100次，发现训练次数多了，b越来越接近理论值，但是w稍微下降了
#w=w-lr*w.grad,w=15-0.1*0,w2=15-0.1*0.1,ypred-y=14.99-15=-0.01


#第五步，用for 遍历每一个数，对应就是训练次数，目标设置100次

loss_list=[]#新增！！
for i in range(epoch):
    y_pred = model(x)# 前向传播，model就是那个一次方程

    loss = criterion(y_pred,y)

    optimizer.zero_grad()#清空梯度
#逻辑与原先一样，只是pytorch帮管理参数了
    loss.backward()#精华，自动求梯度

    optimizer.step()

    loss_list.append(loss.item())




print("训练完成")
print("w,b=",list(model.parameters()))#输出训练结果

#输出图表，绘制真实值和预测值
plt.scatter(x.numpy(),y.numpy())#x轴和y轴都以numpy数组表示输出，描绘
plt.plot(x.numpy(),model(x).detach().numpy())
plt.show()

plt.plot(loss_list)
plt.title("Loss Curve")
plt.show()