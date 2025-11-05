复现dualpronet：
输入：连续的n帧imu数据(acc,gyro)
输出：imu的noise参数

经过测试，把此网络放在msckf的preintegrate中，替换原来离线标定的imu的方差，rmse差异不大

分析原因：影响msckf的效果的影响因素：
1. 视觉观测：特征点提取，精度和质量都会影响
2. sliding window的加入策略，以及solve时的margin frame选择策略
可能相对于这两个影响因素来说，imu的方差影响是比较小的
继续调研网络结构的改进


