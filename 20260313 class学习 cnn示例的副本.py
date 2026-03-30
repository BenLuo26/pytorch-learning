import torch
import torch.nn as nn
import torch.nn.functional as F

class AlphaZeroNet(nn.Module):#造一个叫alphaZeroNet 的机器人，它的祖宗说pytorch的官方机器人nn.Module(所以它继承了祖宗所有钞能力）

    def __init__(self):#开箱清单，只要创建机器人，第一件事就是买零件（定义层），self代表机器人的自我意识
        super(AlphaZeroNet, self).__init__()

        self.conv1 =nn.Conv2d(1,32,kernel_size=3,stride=1,padding=1)

        self.conv2 =nn.Conv2d(32,64,kernel_size=3,stride=1,padding=1)

        self.dropout=nn.Dropout2d(0.25)

        self.fc1 = nn.Linear(9216,128)
        self.fc2 = nn.Linear(128,10)


    def forward(self,x): #这是工作流程，这个函数规定数据怎么走
        x=F.relu(self.conv1(x))
        x=F.relu(self.conv2(x))

        x=F.max_pool2d(x,2)
        x=self.dropout(x)

        x=torch.flatten(x,1)
        x=F.relu(self.fc1(x))

        output=self.fc2(x)
        return output


model = AlphaZeroNet()
print(model)