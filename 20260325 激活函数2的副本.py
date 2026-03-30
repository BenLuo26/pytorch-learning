import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.family'] = 'Arial Unicode MS'  # Mac常用中文字体
# Windows 可以用 'SimHei' 或 'Microsoft YaHei'

x=torch.linspace(-2*3.14,2*3.14,200).view(-1,1)
y=torch.sin(x)+0.3*x

model=nn.Sequential(
    nn.Linear(1,100),#Linear的大小写很重要，如果l小写会无法输出函数
    nn.Tanh(),
    nn.Linear(100,100),
    nn.Tanh(),
    nn.Linear(100,1),


)

loss_fn = nn.MSELoss()
optimizer=torch.optim.SGD(model.parameters(),lr=0.01)

loss_list=[]
for epoch in range(3000):
    y_pred = model(x)
    loss = loss_fn(y_pred,y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    loss_list.append(loss.item())

    if epoch%500==0:
        print(epoch,loss.item())




print(loss_list)


plt.scatter(x.numpy(),y.numpy(),label="真实数据")
plt.plot(x.numpy(),model(x).detach().numpy(),label="预测曲线")
plt.legend()
plt.show()


plt.plot(loss_list,label="损失函数")
plt.title("Loss curve")
plt.show()