import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

#第一步，生成训练数据
x=torch.linspace(-2*3.14,2*3.14,200).view(-1,1)#linspace模型，等距离生成点，比如这里从-5到5等距离生成100个x，然后让电脑猜对应的y
y=torch.sin(x)

#第二步，创建神经网络
model=nn.Sequential(
   nn.Linear(1,50),
   nn.Tanh(),#平滑，正负波动，适合波浪形正负交替型函数
   nn.Linear(50,1)#这里一开始输入错写成10，3,然后电脑警告说预测值和答案不匹配，输出和目标没有对齐，shape需要一样才行
    #UserWarning: Using a target size (torch.Size([100, 1])) that is different to the input size (torch.Size([100, 3])). This will likely lead to incorrect results due to broadcasting. Please ensure they have the same size.
  #return F.mse_loss(input, target, reduction=self.reduction)
)

#创建损失函数
loss_fn = nn.MSELoss()

#创建优化器
optimizer=torch.optim.SGD(model.parameters(),lr=0.01)#这里一开始括号写在parameter后，应该是再lr=0.01后，另外漏写 torch.optim直接写了optim也报错了

#开始训练模型

for epoch in range(5000):

    y_pred = model(x)

    loss = loss_fn(y_pred,y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epoch%500==0:#（新增，当epoch能被200整除时执行代码，相当于每200次问一下电脑，猜的结果接近答案了吗？
        print(epoch,loss.item())



plt.scatter(x.detach().numpy(),y.detach().numpy())

plt.plot(x.detach().numpy(),
         model(x).detach().numpy()
)

plt.show()


