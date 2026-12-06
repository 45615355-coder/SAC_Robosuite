#include "mmc_definitions.h"
#include "mmcpplib.h"
#include "niezi_2025_12_10.h" // Application header file.
#include <iostream>
#include <sys/time.h> // For time structure
#include <signal.h>   // For Timer mechanism
#include "motor_motion.h"
#include "Register_relation_2025_12_10.h"
#include "math.h"
#include <fstream>
#include <iomanip>
#include <cmath>    // 用于浮点数的abs
#include <cstdlib>  // 用于整数的abs（C风格）

// 程序实现的功能是XYZ模组的主从运动，以及RCM模组的主从运动。
// 具体操作为-1.上位机选择主从控制2.踩下右脚踏，并按住手柄上的黑色按键开始XYZ主从运动。
// 3.踩下左脚踏为开始RCM主从运动，按住手柄黑色按钮为3轴联动，安住手柄白色按钮表示进给轴单独运动。 1111

void Robot_1_angle_to_count(double Axis_X, double Axis_Y, double Axis_Z, double Axis_XUANZHUAN, double Axis_FUYANG, double Axis_JINJI, double r[6]);
void Robot_1_count_to_angle(double count_axis_07, double count_axis_08, double count_axis_09, double count_axis_10, double count_axis_11, double count_axis_12, double r[6]);
void Robot_1_forward_solution(double Axis_X, double Axis_Y, double Axis_Z, double Axis_XUANZHUAN, double Axis_FUYANG, double Axis_JINJI, double D6_X, double D6_Y, double r[3]);
void Robot_1_inverse_solution(double RCM_X, double RCM_Y, double RCM_Z, double eyeball_center_x, double eyeball_center_y, double eyeball_center_z, double r[6]);

FuzzyController controller;
int main()
{
    MainInit(); // 检查完毕设置完六个轴。
    MMC_DestroySYNCTimer(gConnHndl);
    MMC_CreateSYNCTimer(gConnHndl, SILCallBackFun_TOTAL, 1); // 标志位函数。
    MachineSequences();                                      //  状态机函数
    MainClose();
    return 1;
}

void MainInit()
{
    gConnHndl = cConn.ConnectIPCEx(0x7fffffff, (MMC_MB_CLBK)CallbackFunc);
    cHost.MbusStartServer(gConnHndl, 1);
    CMMCPPGlobal::Instance()->RegisterRTE(OnRunTimeError);
    cConn.RegisterEventCallback(MMCPP_MODBUS_WRITE, (void *)ModbusWrite_Received);
    cConn.RegisterEventCallback(MMCPP_EMCY, (void *)Emergency_Received);

    stSingleDefault.fEndVelocity = 0;
    stSingleDefault.dbDistance = 100000;
    stSingleDefault.dbPosition = 0;
    stSingleDefault.fVelocity = 100000;
    stSingleDefault.fAcceleration = 1000000;
    stSingleDefault.fDeceleration = 1000000;
    stSingleDefault.fJerk = 20000000;
    stSingleDefault.eDirection = MC_POSITIVE_DIRECTION;
    stSingleDefault.eBufferMode = MC_BUFFERED_MODE;
    stSingleDefault.ucExecute = 1;
    // 四百万的俯仰轴参数
    FuyangDefault.fEndVelocity = 0;
    FuyangDefault.dbDistance = 100000;
    FuyangDefault.dbPosition = 0;
    FuyangDefault.fVelocity = 4000000;
    FuyangDefault.fAcceleration = 40000000;
    FuyangDefault.fDeceleration = 40000000;
    FuyangDefault.fJerk = 20000000;
    FuyangDefault.eDirection = MC_POSITIVE_DIRECTION;
    FuyangDefault.eBufferMode = MC_BUFFERED_MODE;
    FuyangDefault.ucExecute = 1;

    char Axisname[100];
    for (int i = 1; i < MAX_AXES; i++) // 修改轴数为4，调试3电机联动实验用
    {
        sprintf(Axisname, "a%02d", i);
        cAxis[i].InitAxisData(Axisname, gConnHndl);
        ds402[i].InitAxisData(Axisname, gConnHndl);
        if (i == 10)
        {
            cAxis[i].SetDefaultParams(FuyangDefault);
            // cout<<"旋转轴参数已成功设定"<<endl;
        }
        else
        {
            cAxis[i].SetDefaultParams(stSingleDefault);
        }
        // cAxis[i].SetDefaultParams(stSingleDefault); //设置轴的初始参数

        giStatus = cAxis[i].ReadStatus();
        if (giStatus & NC_AXIS_ERROR_STOP_MASK)
        {
            cAxis[i].Reset();
            sleep(1);
            giStatus = cAxis[i].ReadStatus();
            if (giStatus & NC_AXIS_ERROR_STOP_MASK)
            {
                printf("Axis a%02d in Err Aborting.", i); // 输出，出现错误的轴；
                exit(0);
            }
        }
    }
    stVectorDefault.fAcceleration = 10000.0;
    stVectorDefault.fDeceleration = 10000.0;
    stVectorDefault.fJerk = 10000000.0;
    stVectorDefault.fVelocity = 10000.0;
    stVectorDefault.eBufferMode = MC_BUFFERED_MODE;
    stVectorDefault.eTransitionMode = MC_TM_NONE_MODE;
    stVectorDefault.eCoordSystem = MC_ACS_COORD;
    stVectorDefault.m_uiExecDelayMs = 0;
    stVectorDefault.ucSuperimposed = 0;
    stVectorDefault.ucExecute = 1;

    //	cVector.InitAxisData("v01", gConnHndl);    //六轴联动命名
    //	RCM_Vector.InitAxisData("v02", gConnHndl);  //RCM运动联动命名
    //	cVector.SetDefaultParams(stVectorDefault); //RCM轴组运动
    //	RCM_Vector.SetDefaultParams(stVectorDefault); //RCM轴组运动

    Command_clear(); // 清除保留在 MODBUS缓存区中的最后一次通话,清除0,1寄存器

    All_motor_power_off(); // 电机断电
    memset(mbus_write_in.regArr, 0x0, 250);
    cout << "初始化完成" << endl;
    return;
}

int OnRunTimeError(const char *msg, unsigned int uiConnHndl, unsigned short usAxisRef, short sErrorID, unsigned short usStatus)
{
    MMC_CloseConnection(uiConnHndl);
    printf("MMCPPExitClbk: Run time Error in function %s, axis ref=%d, err=%d, status=%d, bye\n", msg, usAxisRef, sErrorID, usStatus);
    exit(0);
}

int CallbackFunc(unsigned char *recvBuffer, short recvBufferSize, void *lpsock)
{
    ReadAllInputData();
    // Which function ID was received ...
    switch (recvBuffer[1])
    {
    case EMCY_EVT:
        //
        // Please note - The emergency event was registered.
        // printf("Emergency Event received\r\n") ;
        break;
    case MOTIONENDED_EVT:
        printf("Motion Ended Event received\r\n");
        break;
    case HBEAT_EVT:
        printf("H Beat Fail Event received\r\n");
        break;
    case PDORCV_EVT:
        printf("PDO Received Event received - Updating Inputs\r\n");
        break;
    case DRVERROR_EVT:
        printf("Drive Error Received Event received\r\n");
        break;
    case HOME_ENDED_EVT:
        printf("Home Ended Event received\r\n");
        break;
    case SYSTEMERROR_EVT:
        printf("System Error Event received\r\n");
        break;
        /* This is commented as a specific event was written for this function. Once it occurs
         * the ModbusWrite_Received will be called
            case MODBUS_WRITE_EVT:
            // TODO Update additional data to be read such as function parameters.
            // TODO Remove return 0 if you want to handle as part of callback.
            return 0;
            printf("Modbus Write Event received - Updating Outputs\r\n") ;

            break ;
        */
    }
    //
    return 1;
}

void ReadAllInputData()
{ // 读取不同的寄存器的值
    mbus_read_in.startRef = MODBUS_READ_OUTPUTS_INDEX;
    mbus_read_in.refCnt = MODBUS_READ_CNT;
    MMC_MbusReadHoldingRegisterTable_wrapper(&mbus_read_in, &mbus_read_out); // 读取寄存器，并判断寄存器的值。
    giCommand_mode = mbus_read_out.regArr[0];                                // 总状态位为0；
    giCommand_execute = mbus_read_out.regArr[1];                             // 命令执行位为1；
    giAxis = mbus_read_out.regArr[2];                                        // 将需要移动的电机轴输入到寄存器2中。

    //    RCM_Scaling=mbus_read_out.regArr[3];               //将需要移动的电机轴输入到寄存器3中。

    // 主手实际位置
    for (int i = 1; i < 7; i++)
    {
        if (mbus_read_out.regArr[3 * i] > 0)
        {
            X_V[i] = mbus_read_out.regArr[3 * i + 1] + mbus_read_out.regArr[3 * i + 2] * 0.0001;
        }
        else if (mbus_read_out.regArr[3 * i] < 0)
        {
            X_V[i] = -(mbus_read_out.regArr[3 * i + 1] + mbus_read_out.regArr[3 * i + 2] * 0.0001);
        }
        else
            X_V[i] = 0;
    }
    Master_motion = mbus_read_out.regArr[24]; // 主手按键指令，或是脚踏信息指令
    feed_motion = mbus_read_out.regArr[25];   // 主手按键指令，或是脚踏信息指令
    FBG_force_x_1 = mbus_read_out.regArr[27] * (mbus_read_out.regArr[28] + mbus_read_out.regArr[29] * 0.0001);
//    FBG_force_x_1 = -FBG_force_x_1;
    // 力滤波处理
    if (abs(FBG_force_x_1) < 1000)//
    {
        Force_x_04 = Force_x_03;
        Force_x_03 = Force_x_02;
        Force_x_02 = Force_x_01;
        Force_x_01 = FBG_force_x_1;
        // 滑动取值
        FBG_force_x_1 = (Force_x_04 + Force_x_03 + Force_x_02 + Force_x_01) / 4;
    }
    else if (FBG_force_x_1 >= 1000)
    {
        Force_x_04 = 0;
        Force_x_03 = 0;
        Force_x_02 = 0;
        Force_x_01 = 0;
    }
    FBG_force_y_1 = mbus_read_out.regArr[30] * (mbus_read_out.regArr[31] + mbus_read_out.regArr[32] * 0.0001);
//    FBG_force_y_1 = -FBG_force_y_1;
    if (abs(FBG_force_y_1) < 1000)
    {
        Force_y_04 = Force_y_03;
        Force_y_03 = Force_y_02;
        Force_y_02 = Force_y_01;
        Force_y_01 = FBG_force_y_1;
        // 滑动取值
        FBG_force_y_1 = (Force_y_04 + Force_y_03 + Force_y_02 + Force_y_01) / 4;
    }
    else if (FBG_force_y_1 >= 1000)
    {
        Force_y_04 = 0;
        Force_y_03 = 0;
        Force_y_02 = 0;
        Force_y_01 = 0;
    }
//    FBG_force_y_2 = mbus_read_out.regArr[36] * (mbus_read_out.regArr[37] + mbus_read_out.regArr[38] * 0.0001);
//    FBG_force_y_2 = -1.0 * FBG_force_y_2;
//    // 力滤波处理
//    if (abs(FBG_force_y_2) < 1000)
//    {
//        Force_y_08 = Force_y_07;
//        Force_y_07 = Force_y_06;
//        Force_y_06 = Force_y_05;
//        Force_y_05 = FBG_force_y_2;
//        // 滑动取值
//        FBG_force_y_2 = (Force_y_08 + Force_y_07 + Force_y_06 + Force_y_05) / 4;
//    }
//    else if (FBG_force_y_2 >= 1000)
//    {
//        Force_y_08 = 0;
//        Force_y_07 = 0;
//        Force_y_06 = 0;
//        Force_y_05 = 0;
//    }
//    FBG_force_x_2 = mbus_read_out.regArr[33] * (mbus_read_out.regArr[34] + mbus_read_out.regArr[35] * 0.0001);
//    FBG_force_x_2 = 1.0 * FBG_force_x_2;
//    if (abs(FBG_force_x_2) < 1000)
//    {
//        Force_x_08 = Force_x_07;
//        Force_x_07 = Force_x_06;
//        Force_x_06 = Force_x_05;
//        Force_x_05 = FBG_force_x_2; // x向相反
//        // 滑动取值
//        FBG_force_x_2 = (Force_x_08 + Force_x_07 + Force_x_06 + Force_x_05) / 4;
//    }
//    else if (FBG_force_x_2 >= 1000)
//    {
//        Force_x_08 = 0;
//        Force_x_07 = 0;
//        Force_x_06 = 0;
//        Force_x_05 = 0;
//    }
    return;
}

void MMC_MbusReadHoldingRegisterTable_wrapper(
    MMC_MODBUSREADHOLDINGREGISTERSTABLE_IN *mbus_read_in,
    MMC_MODBUSREADHOLDINGREGISTERSTABLE_OUT *mbus_read_out)
{
    if (MMC_MbusReadHoldingRegisterTable(gConnHndl, mbus_read_in, mbus_read_out) != 0)
    {
        printf("ERROR:%s: MMC_MbusReadHoldingRegisterTable fail \n", __func__);
        exit(-1);
    }
    else
    {
        // printf("mdbus write successfully!\n");
    }
}

int SILCallBackFun_TOTAL(void)
{
    switch (SIL_flag)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1: // X_Y_Z，
    {
        SILCallBackFun();
        break;
    }
    case eSubState_SM1_2: // 运动学RCM运动，进入眼内，修改运动学拟合方式；
    {
        SILCallBack_RCM_2();
        break;
    }
    case eSubState_SM1_5: // 直接式RCM运动，未能进入眼内,进给轴默认在RCM点
    {
        SILCallBack_RCM_1_1();
        break;
    }
    case eSubState_SM1_7: // 进给轴单独运动
    {
        SILCallBackFun_3();
        break;
    }
    case eSubState_SM1_8: // 进给轴运动到0  count
    {
        SILCallBackFun_8();
        break;
    }

    default:
    {
        break;
    }
    }
    return 0;
}

int SILCallBackFun(void)
{

    SIL_count++;

    switch (SubState_SIL_attimadance)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        double sum_button = 0;
        button_filter[filter_times_button] = Master_motion;
        for (int i = 0; i < filter_times_button; i++)
            {
        	button_filter[i] = button_filter[i + 1];
                sum_button += button_filter[i];
            }
        Master_motion = sum_button;
        if (Master_motion>5){
        	Master_motion =1;
        }else{
        	Master_motion=0;
        }
        if (Master_motion == 1)
        {
            X_Y_Z_stemp++;

            X_Y_Z_stemp_T = X_Y_Z_stemp_T + X_Y_Z_stemp;
            // 主手的运动指令
            // 单位周期内，主手位置增量
            if (start_flag == 0)//当master_motion被按下置1时，开始记录XYZ初始位置，并将start_flag置1，标志开始运动
            {
                X_start_position = X_giTarPos;
                Y_start_position = Y_giTarPos;
                Z_start_position = Z_giTarPos;
                start_flag = 1;
            }

            double delta_x_master = (X_giTarPos - X_start_position) * 10;
            double delta_y_master = (Y_giTarPos - Y_start_position) * 10;
            double delta_z_master = (Z_giTarPos - Z_start_position) * 100;
            if (abs(delta_x_master) < 0.5)
            {
                delta_x_master = 0;
            }
            if (abs(delta_y_master) < 0.5)
            {
                delta_y_master = 0;
            }
            if (abs(delta_z_master) < 0.5)
            {
                delta_z_master = 0;
            }
            //零力
//          delta_x_master = 0;
//			delta_y_master = 0;
//			delta_z_master = 0;

//            double master_v_index = 5;
            double position_index = 1;
//            double master_verlocity_x = (delta_x_master - delta_x_master_last)* master_v_index;
//            double master_verlocity_y = (delta_y_master - delta_y_master_last)* master_v_index;
//            double master_verlocity_z = (delta_z_master - delta_z_master_last) * master_v_index;
//            double master_verlocity_x = (delta_x_master)* master_v_index;
//            double master_verlocity_y = (delta_y_master)* master_v_index;
            delta_x_master_last = delta_x_master;
            delta_y_master_last = delta_y_master;
            delta_z_master_last = delta_z_master;

            system_count = SIL_count - SIL_count_T;
            SIL_count_T = SIL_count;
            if (SIL_count_T == 1)
            {
                system_count = 20;
            }
            // system_T=system_count*0.001;
            //**********************************************************************************************
            // 机器人1的期望位置计算
            count_robot_1_01 = cAxis[1].GetActualPosition();
            count_robot_1_02 = cAxis[2].GetActualPosition();
            count_robot_1_03 = cAxis[3].GetActualPosition(); // X方向对应的D3是相反的
            count_robot_1_04 = cAxis[4].GetActualPosition();
            count_robot_1_05 = cAxis[5].GetActualPosition();
            count_robot_1_06 = cAxis[6].GetActualPosition();

            Robot_1_count_to_angle(count_robot_1_01, count_robot_1_02, count_robot_1_03, count_robot_1_04, count_robot_1_05, count_robot_1_06, angle_robot_1);
            Robot_1_forward_solution(*angle_robot_1, *(angle_robot_1 + 1), *(angle_robot_1 + 2), *(angle_robot_1 + 3), *(angle_robot_1 + 4), 0, 0, 0, RCM);
            Robot_1_forward_solution(*angle_robot_1, *(angle_robot_1 + 1), *(angle_robot_1 + 2), *(angle_robot_1 + 3), *(angle_robot_1 + 4), *(angle_robot_1 + 5), 0, 0, desired_position_last_robot_1);

            RCM_x_1 = *RCM;
            RCM_y_1 = *(RCM + 1);
            RCM_z_1 = *(RCM + 2);

            double desired_position_x_robot_1 = *desired_position_last_robot_1 ;
            double desired_position_y_robot_1 = *(desired_position_last_robot_1+1) ;
            double desired_position_z_robot_1 = *(desired_position_last_robot_1+2);

//            double desired_position_x_robot_1 = origin_position_x + delta_x_master * Scaling_factor;
//            double desired_position_y_robot_1 = origin_position_y + delta_y_master * Scaling_factor;
//            double desired_position_z_robot_1 = origin_position_z + delta_z_master * Scaling_factor;

            // Fuzzy
//            double lamuda_x = coefficient(abs(FBG_force_x_1), F_low_x, F_high_x, k_x);
//            double sigma_x = coefficient(abs(master_verlocity_x), MV_low_x, MV_high_x, k_master_x);
//            double lamuda_y = coefficient(abs(FBG_force_y_1), F_low_y, F_high_y, k_y);
//            double sigma_y = coefficient(abs(master_verlocity_y), MV_low_y, MV_high_y, k_master_y);
//            if (FBG_force_x_1<0){
//            	lamuda_x = -lamuda_x;//这里因为coefficient的函数特点，输出值lamuda_x为正
//            }
//            if (master_verlocity_x<0){
//            	sigma_x = -sigma_x;
//            }
//            if (FBG_force_y_1<0){
//                lamuda_y = -lamuda_y;
//            }
//            if (master_verlocity_y<0){
//                sigma_y = -sigma_y;
//            }
//            double K_f_x, K_i_x, K_f_y, K_i_y;
////            controller.calculateGains(&K_f_x, &K_i_x, lamuda_x, sigma_x);
////            controller.calculateGains(&K_f_y, &K_i_y, lamuda_y, sigma_y);
//            double index_K_f = 3.0;
//            double index_K_i = 10.0;
//            K_f_x = K_f_x * index_K_f;
//            K_f_y = K_f_y * index_K_f;
//            K_i_x = K_i_x * index_K_i;
//            K_i_y = K_i_y * index_K_i;
//
//            alpha_beta(attimidance_M, attimidance_B_x_1, K_i_x, alpha_and_beta_x);
//            alpha_beta(attimidance_M, attimidance_B_y_1, K_i_y, alpha_and_beta_y);
            //零力d

            double delta_F_x = abs(FBG_force_x_1) - F_low_x;
            double delta_F_y = abs(FBG_force_y_1) - F_low_y;
            if (abs(FBG_force_x_1) < abs(F_low_x)){
            	delta_F_x = 0;
            }
            if (abs(FBG_force_y_1) < abs(F_low_y)){
                delta_F_y = 0;
            }
            // e_l 保护？
//            e_l_x = e_l_caculate(delta_F_x, K_f_x, attimidance_M, alpha_and_beta_x[1], system_T, e_l_x);
//            e_l_y = e_l_caculate(delta_F_y, K_f_y, attimidance_M, alpha_and_beta_y[1], system_T, e_l_y);
            // 导纳控制
//            double u_robot_1_x = u_caculate(position_theory_robot_1_x_last, velocity_theory_robot_1_x_last, attimidance_M,
//                                            attimidance_B_x_1, K_i_x, alpha_and_beta_x[0], alpha_and_beta_x[1], e_l_x, sita);
//            double u_robot_1_y = u_caculate(position_theory_robot_1_y_last, velocity_theory_robot_1_y_last, attimidance_M,
//                                            attimidance_B_y_1, K_i_y, alpha_and_beta_y[0], alpha_and_beta_y[1], e_l_y, sita);

            // 阈值自适应控制
            double threshold_output_x[2], threshold_output_y[2];

            Threshold_caculate(FBG_force_x_1, F_0_x, t_current, delta_t,
                              alpha_x, K_f_x, gama_x, threshold_output_x);

            Threshold_caculate(FBG_force_y_1, F_0_y, t_current, delta_t,
                              alpha_y, K_f_y, gama_y, threshold_output_y);

            // 速度指令
            velocity_theory_robot_1_x = threshold_output_x[0];
            velocity_theory_robot_1_y = threshold_output_y[0];

            // 自适应参数
            alpha_x = threshold_output_x[1];
            alpha_y = threshold_output_y[1];

            // 时间
            t_current += system_T;

            // 补偿
//            //零力
//            velocity_theory_robot_1_x = admittance_control(delta_F_x, position_theory_robot_1_x_last, velocity_theory_robot_1_x_last, u_robot_1_x,
//                                                           K_f_x, attimidance_M, attimidance_B_x_1, K_i_x);
//            velocity_theory_robot_1_y = admittance_control(delta_F_y, position_theory_robot_1_y_last, velocity_theory_robot_1_y_last, u_robot_1_y,
//                                                           K_f_y, attimidance_M, attimidance_B_y_1, K_i_y);
            if (FBG_force_x_1<0){
            	velocity_theory_robot_1_x = -velocity_theory_robot_1_x;
            }
            if (FBG_force_y_1<0){
            	velocity_theory_robot_1_y = -velocity_theory_robot_1_y;
            }
            // 滑动取值
            double sum_1_x = 0;
            if (force_flag_1_x != 0)
            {
                Velocity_robot_1_x_filter[filter_times_1_x] = velocity_theory_robot_1_x;
                for (int i = 0; i < filter_times_1_x; i++)
                {
                    Velocity_robot_1_x_filter[i] = Velocity_robot_1_x_filter[i + 1];
                    sum_1_x += Velocity_robot_1_x_filter[i];
                }
                velocity_theory_robot_1_x = sum_1_x / filter_times_1_x;
            }
            //
            position_theory_robot_1_x = velocity_theory_robot_1_x * system_T; // 函数返回位置增量        力x向相反
            velocity_theory_robot_1_x_last = velocity_theory_robot_1_x;
            position_theory_robot_1_x_last = position_theory_robot_1_x;
            position_theory_robot_1_x_last = position_theory_robot_1_x_last * position_index;


            // 滑动取值
            double sum_1_y = 0;
            if (force_flag_1_y != 0)
            {
                Velocity_robot_1_y_filter[filter_times_1_y] = velocity_theory_robot_1_y;
                for (int i = 0; i < filter_times_1_y; i++)
                {
                    Velocity_robot_1_y_filter[i] = Velocity_robot_1_y_filter[i + 1];
                    sum_1_y += Velocity_robot_1_y_filter[i];
                }
                velocity_theory_robot_1_y = sum_1_y / filter_times_1_y;
            }
            //
            //			position_theory_robot_1_x = velocity_theory_robot_1_y*system_T;
            position_theory_robot_1_y = velocity_theory_robot_1_y * system_T; // 函数返回位置增量            力y向相反
            velocity_theory_robot_1_y_last = velocity_theory_robot_1_y;
            position_theory_robot_1_y_last = position_theory_robot_1_y;
            position_theory_robot_1_y_last = position_theory_robot_1_y_last * position_index;

            FBG_force_x_1_last = FBG_force_x_1;
            FBG_force_y_1_last = FBG_force_y_1;

            // 测试无力补偿

            //			if (force_flag_1_x == 0)
            //			{
            //				position_theory_robot_1_x_last = 0;
            //				position_theory_robot_1_x = 0;
            //			}
            //			if (force_flag_1_y == 0)
            //			{
            //				position_theory_robot_1_y_last = 0;
            //				position_theory_robot_1_y = 0;
            //			}
            if (abs(FBG_force_x_1) < abs(F_low_x)){
            	position_theory_robot_1_x_last = 0;
            }
            if (abs(FBG_force_y_1) < abs(F_low_y)){
                position_theory_robot_1_y_last = 0;
            }
//            position_theory_robot_1_x_last = 0;
//            position_theory_robot_1_y_last = 0; // 先不力跟随，测试desire_force
//            position_theory_robot_1_x = 0;
//            position_theory_robot_1_y = 0;
////            if (FBG_force_x_1>20){
//            	position_theory_robot_1_x_last =0.1;
//            	position_theory_robot_1_x = 0.1;
//            }else if (FBG_force_x_1<-20){
//            	position_theory_robot_1_x_last=-0.1;
//            	position_theory_robot_1_x = -0.1;
//            }
//            if (FBG_force_y_1>20){
//                position_theory_robot_1_y_last =0.1;
//                position_theory_robot_1_y = 0.1;
//            }else if (FBG_force_y_1<-20){
//                position_theory_robot_1_y_last=-0.1;
//                position_theory_robot_1_y = -0.1;
//            }
            // 受力后补偿RCM点偏差
            Robot_1_forward_solution(*angle_robot_1, *(angle_robot_1 + 1), *(angle_robot_1 + 2), *(angle_robot_1 + 3), *(angle_robot_1 + 4), *(angle_robot_1 + 5), position_theory_robot_1_x_last, position_theory_robot_1_y_last, base_position_robot_1); // 末端调整后位置在基座标系位置

            // RCM点不累和
            delta_position_x_robot_1 = *base_position_robot_1 - *desired_position_last_robot_1;
            delta_position_y_robot_1 = *(base_position_robot_1 + 1) - *(desired_position_last_robot_1+1);
            delta_position_z_robot_1 = *(base_position_robot_1 + 2) - *(desired_position_last_robot_1+2); // delta_P需要进行累和

            // desired_position_x_robot_1是RCM点的参考轨迹
            desired_position_x_robot_1_middle = desired_position_x_robot_1 + delta_position_x_robot_1;
            desired_position_y_robot_1_middle = desired_position_y_robot_1 + delta_position_y_robot_1;
            desired_position_z_robot_1_middle = desired_position_z_robot_1 + delta_position_z_robot_1; // 计算出的是RCM点的位置

//            desired_position_x_robot_1_middle = *desired_position_last_robot_1;
//            desired_position_y_robot_1_middle = *(desired_position_last_robot_1+1);
//            desired_position_z_robot_1_middle = *(desired_position_last_robot_1+2);
//            Robot_1_inverse_solution(RCM_x_1, RCM_y_1, RCM_z_1, *desired_position_last_robot_1, *(desired_position_last_robot_1+1), *(desired_position_last_robot_1+2), angle_inverse_robot_1);

            Robot_1_inverse_solution(RCM_x_1, RCM_y_1, RCM_z_1, desired_position_x_robot_1_middle, desired_position_y_robot_1_middle, desired_position_z_robot_1_middle, angle_inverse_robot_1);
//            Robot_1_inverse_solution(RCM_x_1, RCM_y_1, RCM_z_1, *base_position_robot_1, *(base_position_robot_1 + 1), *(base_position_robot_1 + 2), angle_inverse_robot_1);
            Robot_1_angle_to_count(*angle_inverse_robot_1, *(angle_inverse_robot_1 + 1), *(angle_inverse_robot_1 + 2), *(angle_inverse_robot_1 + 3), *(angle_inverse_robot_1 + 4), *(angle_inverse_robot_1 + 5), count_robot_1);


            // 机器人1的速度计算
            double V_index = 5;
            double master_V_index = 0.5;
//            Velocity_robot_1_01 = (*count_robot_1 - count_robot_1_01) * V_index; /// system_T
//            Velocity_robot_1_02 = (*(count_robot_1 + 1) - count_robot_1_02) * V_index;
//            Velocity_robot_1_03 = (*(count_robot_1 + 2) - count_robot_1_03) * V_index;
            Velocity_robot_1_01 = 0; /// system_T
            Velocity_robot_1_02 = 0;
            Velocity_robot_1_03 = 0;
            Velocity_robot_1_04 = (*(count_robot_1 + 3) - count_robot_1_04) * V_index - delta_y_master * 1000 *master_V_index;//前半截是控制的影响，后半截是主手的影响
            Velocity_robot_1_05 = (*(count_robot_1 + 4) - count_robot_1_05) * V_index - delta_z_master * 1000 *master_V_index;
            Velocity_robot_1_06 = (*(count_robot_1 + 5) - count_robot_1_06) * V_index - delta_x_master * 200  *master_V_index; //(*(count_robot_1+5)- count_robot_1_06)/system_T
//            Velocity_robot_1_04 = delta_y_master * 2000;
//            Velocity_robot_1_05 = delta_z_master * 1000;
//            Velocity_robot_1_06 = delta_x_master * 1000;

            if(abs(*(count_robot_1 + 4))<1000){
            	Velocity_robot_1_05 = 0;
            }


            if ((*(count_robot_1 + 3) > 200000) & (Velocity_robot_1_04 > 0))
            {
            	Velocity_robot_1_04 = 0;
            }
            else if ((*(count_robot_1 + 3) < -80000) & (Velocity_robot_1_04 < 0))
            {
            	Velocity_robot_1_04 = 0;
            }
            // 进给保护
            if ((*(count_robot_1 + 4) > 100000) & (Velocity_robot_1_05 > 0))
            {
            	Velocity_robot_1_05 = 0;
            }
            else if ((*(count_robot_1 + 4) < -120000) & (Velocity_robot_1_05 < 0))
            {
            	Velocity_robot_1_05 = 0;
            }                                                                            // 俯仰保护
            int XYZ_velocity_max = 10000;
            int pitch_feed_velocity_max = 10000;
            int jingei_velocity_max = 5000;
            int rotation_velocity_max = 2000;
            // 机器人1速度保护
            // 07轴
            if (Velocity_robot_1_01 > XYZ_velocity_max)
            {
                Velocity_robot_1_01 = XYZ_velocity_max;
            }
            else if (Velocity_robot_1_01 < -XYZ_velocity_max)
            {
                Velocity_robot_1_01 = -XYZ_velocity_max;
            }
            // 08轴
            if (Velocity_robot_1_02 > XYZ_velocity_max)
            {
                Velocity_robot_1_02 = XYZ_velocity_max;
            }
            else if (Velocity_robot_1_02 < -XYZ_velocity_max)
            {
                Velocity_robot_1_02 = -XYZ_velocity_max;
            }
            // 09轴
            if (Velocity_robot_1_03 > XYZ_velocity_max)
            {
                Velocity_robot_1_03 = XYZ_velocity_max;
            }
            else if (Velocity_robot_1_03 < -XYZ_velocity_max)
            {
                Velocity_robot_1_03 = -XYZ_velocity_max;
            }
            // 10轴
            if (Velocity_robot_1_04 > pitch_feed_velocity_max)
            {
                Velocity_robot_1_04 = pitch_feed_velocity_max;
            }
            else if (Velocity_robot_1_04 < -pitch_feed_velocity_max)
            {
                Velocity_robot_1_04 = -pitch_feed_velocity_max;
            }
            // 11轴
            if (Velocity_robot_1_05 > jingei_velocity_max)
            {
                Velocity_robot_1_05 = jingei_velocity_max;
            }
            else if (Velocity_robot_1_05 < -jingei_velocity_max)
            {
                Velocity_robot_1_05 = -jingei_velocity_max;
            }
            // 12轴
            if (Velocity_robot_1_06 > rotation_velocity_max)
            {
                Velocity_robot_1_06 = rotation_velocity_max;
            }
            else if (Velocity_robot_1_06 < -rotation_velocity_max)
            {
                Velocity_robot_1_06 = -rotation_velocity_max;
            }

            if (X_Y_Z_stemp_T % 10 == 0)
            {

                cout << "第" << X_Y_Z_stemp_T / 10 << "次" << endl;
//                cout << "error_1=" << sqrt((RCM_x_1 - Ball_center_x_1) * (RCM_x_1 - Ball_center_x_1) + (RCM_y_1 - Ball_center_y_1) * (RCM_y_1 - Ball_center_y_1) + (RCM_z_1 - Ball_center_z_1) * (RCM_z_1 - Ball_center_z_1)) << endl;
                cout << "                          " << endl;
                //				cout << "position_theory_robot_1_x=" << position_theory_robot_1_x << endl;
                //				cout << "position_theory_robot_1_y=" << position_theory_robot_1_y << endl;

//                cout << "delta_x_master=" << delta_x_master << endl;
//                cout << "delta_y_master=" << delta_y_master << endl;
//                cout << "delta_z_master=" << delta_z_master << endl;

//                cout << "master_verlocity_x=" << master_verlocity_x << endl;
//                cout << "master_verlocity_y=" << master_verlocity_y << endl;
//                cout << "master_verlocity_z=" << master_verlocity_z << endl;

                cout << "FBG_force_x_1=" << FBG_force_x_1 << endl;
                cout << "FBG_force_y_1=" << FBG_force_y_1 << endl;

//                cout << "Velocity_robot_1_01=" << Velocity_robot_1_01 << endl;
//                cout << "Velocity_robot_1_02=" << Velocity_robot_1_02 << endl;
//                cout << "Velocity_robot_1_03=" << Velocity_robot_1_03 << endl;
//                cout << "Velocity_robot_1_04=" << Velocity_robot_1_04 << endl;
//                cout << "Velocity_robot_1_05=" << Velocity_robot_1_05 << endl;
//                cout << "Velocity_robot_1_06=" << Velocity_robot_1_06 << endl;

//                cout << "RCM_x_1=" << RCM_x_1 << endl;
//                cout << "RCM_y_1=" << RCM_y_1 << endl;
//                cout << "RCM_z_1=" << RCM_z_1 << endl;

//                cout << "desired_position_x_robot_1=" << desired_position_x_robot_1 << endl;
//                cout << "desired_position_y_robot_1=" << desired_position_y_robot_1 << endl;
//                cout << "desired_position_z_robot_1=" << desired_position_z_robot_1 << endl;

//                cout << "base_position_robot_1_x=" << *base_position_robot_1 << endl;
//                cout << "base_position_robot_1_y=" << *(base_position_robot_1+1) << endl;
//                cout << "base_position_robot_1_z=" << *(base_position_robot_1+2) << endl;

//                cout << "inverse_1=" << *angle_inverse_robot_1<<","<<*(angle_inverse_robot_1+1)<<","<<*(angle_inverse_robot_1+2)<<","<<*(angle_inverse_robot_1+3)<<","<<*(angle_inverse_robot_1+4)<<","<<*(angle_inverse_robot_1+5) << endl;
//                cout << "inverse_count_1=" << *count_robot_1<<","<<*(count_robot_1+1)<<","<<*(count_robot_1+2)<<","<<*(count_robot_1+3)<<","<<*(count_robot_1+4)<<","<<*(count_robot_1+5) << endl;
//                cout << "current_count_1=" << count_robot_1_01<<","<<count_robot_1_02<<","<<count_robot_1_03<<","<<count_robot_1_04<<","<<count_robot_1_05<<","<<count_robot_1_06 << endl;

				cout << "position_theory_robot_1_x_last=" << position_theory_robot_1_x_last << endl;
				cout << "position_theory_robot_1_y_last=" << position_theory_robot_1_y_last << endl;

//				cout << "K_f_x=" << K_f_x << ", K_f_y="<<K_f_y<< endl;
//				cout << "K_i_x=" << K_i_x << ", K_i_y="<<K_i_y<< endl;
                //				cout << "delta_F_1_x="<< delta_F_1_x << endl;
                //				cout << "delta_F_1_y="<< delta_F_1_y << endl;
                //				cout << "u_robot_1_x=" << u_robot_1_x << endl;
                //				cout << "u_robot_1_y=" << u_robot_1_y << endl;
                //			 						cout<<"                          "<<endl;
				cout << "Z_giTarPos=" << Z_giTarPos << endl;
				cout << "Z_start_position=" << Z_start_position << endl;
				cout << "X_start_position=" << X_start_position << endl;
				cout << "Y_start_position=" << Y_start_position << endl;

            }
            //// 力/fai/delta数据保存与记录
            Vector_Force_X_1[X_Y_Z_stemp_T] = FBG_force_x_1;
            Vector_Force_Y_1[X_Y_Z_stemp_T] = FBG_force_y_1;

//            Vector_u_X_1[X_Y_Z_stemp_T] = u_robot_1_x;
//            Vector_u_Y_1[X_Y_Z_stemp_T] = u_robot_1_y;

            Vector_end_x_1[X_Y_Z_stemp_T] = desired_position_x_robot_1_middle;
            Vector_end_y_1[X_Y_Z_stemp_T] = desired_position_y_robot_1_middle;
            Vector_end_z_1[X_Y_Z_stemp_T] = desired_position_z_robot_1_middle;

            //			Vector_derForce_X_1[X_Y_Z_stemp_T] = desire_force_robot_1[0];
            //			Vector_derForce_Y_1[X_Y_Z_stemp_T] = desire_force_robot_1[1];
            //
            Vector_position_theory_X_1[X_Y_Z_stemp_T] = position_theory_robot_1_x_last;
            Vector_position_theory_Y_1[X_Y_Z_stemp_T] = position_theory_robot_1_y_last;

            Vector_velocity_X_1[X_Y_Z_stemp_T] = velocity_theory_robot_1_x_last;
            Vector_velocity_Y_1[X_Y_Z_stemp_T] = velocity_theory_robot_1_y_last;
//
//            Vector_K_f_x[X_Y_Z_stemp_T] = K_f_x;
//            Vector_K_i_x[X_Y_Z_stemp_T] = K_i_x;
//            Vector_K_f_y[X_Y_Z_stemp_T] = K_f_y;
//            Vector_K_i_y[X_Y_Z_stemp_T] = K_i_y;
//
//            Vector_el_x[X_Y_Z_stemp_T] = e_l_x;
//            Vector_el_y[X_Y_Z_stemp_T] = e_l_y;
        }
        else
        {
            Velocity_robot_1_01 = 0;
            Velocity_robot_1_02 = 0;
            Velocity_robot_1_03 = 0;
            Velocity_robot_1_04 = 0;
            Velocity_robot_1_05 = 0;
            Velocity_robot_1_06 = 0;

            start_flag = 0;
            X_Y_Z_stemp = 0;
        }
        SubState_SIL_attimadance = eSubState_SM1_2;
    }
    case eSubState_SM1_2:
    {
//        cAxis[1].SetUser60FF(int(Velocity_robot_1_01));
//        cAxis[2].SetUser60FF(int(Velocity_robot_1_02));
//        cAxis[3].SetUser60FF(int(Velocity_robot_1_03));
        cAxis[4].SetUser60FF(int(Velocity_robot_1_04));
        cAxis[5].SetUser60FF(int(Velocity_robot_1_05)); // 进给轴禁用
        cAxis[6].SetUser60FF(int(Velocity_robot_1_06));
        //

        break;
    }
    }

    return 0;
}

void ModbusWrite_Received()
{
    ReadAllInputData();
    SubState_SIL_attimadance = 1;

    if (Master_motion == 1)
    {
        giTimeStamp++;

        X_global = X_giTarPos;
        Y_global = Y_giTarPos;
        Z_global = Z_giTarPos;

        X_giTarPos = X_V[1];
        Y_giTarPos = X_V[2];
        Z_giTarPos = X_V[3];
        X_Y_Z_stemp = 0;
        if (giTimeStamp == 1)
        {
            X_global = X_giTarPos;
            Y_global = Y_giTarPos;
            Z_global = Z_giTarPos;
        }
    }
    else if (feed_motion == 1)
    {
        giTimeStamp++;

        X_global = X_giTarPos;
        Y_global = Y_giTarPos;
        Z_global = Z_giTarPos;

        X_giTarPos = X_V[1];
        Y_giTarPos = X_V[2];
        Z_giTarPos = X_V[3];
        X_Y_Z_stemp = 0;
        if (giTimeStamp == 1)
        {
            X_global = X_giTarPos;
            Y_global = Y_giTarPos;
            Z_global = Z_giTarPos;
        }
    }
    else
    {
        giTimeStamp = 0;
    }
}

void Emergency_Received(unsigned short usAxisRef, short sEmcyCode)
{
    printf("Emergency Message Received on Axis %d. Code: %x\n", usAxisRef, sEmcyCode);
}

void Command_clear() // 最后一次任务结束后清除来自主机的命令
{
    MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_IN mbus_write_in_command_clear;   // mdbus write holding registers  table in
    MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_OUT mbus_write_out_command_clear; // mdbus write holding registers  table out
    mbus_write_in_command_clear.startRef = 0;                              // index of start write modbus register.
    mbus_write_in_command_clear.refCnt = 2;                                // number of indexes to write

    mbus_write_in_command_clear.regArr[0] = 0; // let the command buffer to be zero and thus next circle no task runs if no new command comes
    mbus_write_in_command_clear.regArr[1] = 0;

    MMC_MbusWriteHoldingRegisterTable_wrapper( // 烧录驱动器表格封装————函数  Modbud写保持寄存器封装函数。
        &mbus_write_in_command_clear,
        &mbus_write_out_command_clear);
    //	cout<<"222"<<endl;
}
void MMC_MbusWriteHoldingRegisterTable_wrapper( // 需要重新学习此处定义，和指针的学习
    MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_IN *mbus_write_in,
    MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_OUT *mbus_write_out)
{
    if (MMC_MbusWriteHoldingRegisterTable(gConnHndl, mbus_write_in,
                                          mbus_write_out) != 0)
    { // 如果保持寄存器中的值不为0，那么输出当前的错误。
        printf("ERROR:%s: MMC_MbusWriteHoldingRegisterTable fail \n", __func__);
        exit(-1);
    }
}

int All_motor_power_off()
{
    sleep(1);
    for (int i = 1; i < MAX_AXES; i++)
    {
        sleep(1);
        cAxis[i].PowerOff();
        //		giAxisStatus[i] = cAxis[i].ReadStatus();
        //		if(!(giAxisStatus[i] & NC_AXIS_ERROR_STOP_MASK) && !(giAxisStatus[i]& NC_AXIS_DISABLED_MASK))
        //		{
        cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标速度指令
        cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
        //		}
    }
    sleep(2);
    return 1;
}

void MachineSequences()
{
    MachineSequencesInit();                   // 初始化状态机变量
    EnableMachineSequencesTimer(TIMER_CYCLE); // 这个轮询时间有什么作用，怎么运行的//开启状态机时钟。
    cout << "进去循环，请选择模式" << endl;

    while (!giTerminate)
    {

        MachineSequencesTimer(0); // 一系列函数

        BackgroundProcesses();
    }
    MachineSequencesClose();
    return;
}

void MainClose()
{
    //
    //	Here will come code for all closing processes
    //
    cHost.MbusStopServer();
    MMC_CloseConnection(gConnHndl);
    return;
}

// 意图识别
void sort_max_X_Y_Z(double x, double y, double z)
{
    double ttt, a1, b1, c1, cccc1, cccc2;
    int max_subscript, min_subscript, middle_subscript, max_velocity;
    max_velocity = 30000;
    int dd1 = 0;
    double ideal_scaling = 3;
    x = abs(x);
    y = abs(y);
    z = abs(z);
    ////寻找最大值  ,
    max_subscript = 1;
    min_subscript = 3;
    if (x < y)
    {
        ttt = x; /// 中间变量
        x = y;   // 较大值
        y = ttt; // 较小值
        max_subscript = 2;
        min_subscript = 1;
        dd1 = 1;
    }
    if (x < z)
    {
        ttt = x;           /// 中间变量
        x = z;             // 较大值
        z = ttt;           // 较小值
        max_subscript = 3; // 可知道最大值的下标；
    }
    /// y1中存放的是0或者是1，z1中存放的是1
    if (y < z)
    {
        ttt = y;           /// 中间变量,存放较小值
        y = z;             // 较大值
        z = ttt;           // 较小值
        min_subscript = 1; // 可知道最大值的下标；
        if (dd1 == 1)
        {
            min_subscript = 1; // 可知道最大值的下标；
        }
        else
        {
            min_subscript = 2;
        }
        dd1 = 2;
    }
    if (dd1 == 1)
    {
        min_subscript = 3;
    }
    middle_subscript = 6 - min_subscript - max_subscript;
    if (DataArrayStart1[max_subscript] > max_velocity)
    {
        a1 = max_velocity;
        cccc1 = DataArrayStart1[middle_subscript] / DataArrayStart1[max_subscript];
        cccc2 = DataArrayStart1[min_subscript] / DataArrayStart1[max_subscript];
        b1 = cccc1 * max_velocity;
        c1 = cccc2 * max_velocity;

        if (abs(DataArrayStart1[max_subscript]) > abs(ideal_scaling * DataArrayStart1[middle_subscript]))
        {
            b1 = 0;
            c1 = 0;
        }
        if (abs(DataArrayStart1[max_subscript]) > abs(ideal_scaling * DataArrayStart1[min_subscript]))
        {
            c1 = 0;
        }
    }
    else if (DataArrayStart1[max_subscript] < -max_velocity)
    {
        a1 = -max_velocity;
        cccc1 = DataArrayStart1[middle_subscript] / DataArrayStart1[max_subscript];
        cccc2 = DataArrayStart1[min_subscript] / DataArrayStart1[max_subscript];
        b1 = cccc1 * -max_velocity;
        c1 = cccc2 * -max_velocity;

        if (abs(DataArrayStart1[max_subscript]) > abs(ideal_scaling * DataArrayStart1[middle_subscript]))
        {
            b1 = 0;
            c1 = 0;
        }
        if (abs(DataArrayStart1[max_subscript]) > abs(ideal_scaling * DataArrayStart1[min_subscript]))
        {
            c1 = 0;
        }
    }
    else
    {
        a1 = DataArrayStart1[max_subscript];
        b1 = DataArrayStart1[middle_subscript];
        c1 = DataArrayStart1[min_subscript];
        if (abs(DataArrayStart1[max_subscript]) > abs(ideal_scaling * DataArrayStart1[middle_subscript]))
        {
            b1 = 0;
            c1 = 0;
        }
        if (abs(DataArrayStart1[max_subscript]) > abs(ideal_scaling * DataArrayStart1[min_subscript]))
        {
            c1 = 0;
        }
    }
    DataArrayStart1[max_subscript] = a1;
    DataArrayStart1[middle_subscript] = b1;
    DataArrayStart1[min_subscript] = c1;
    ////已经找到最大值
    return;
}

void MachineSequencesInit()
{
    giTerminate = FALSE; // 结束标志字符  giTerminate
    giCommand = 0;
    giAxis = 0;

    for (int i = 1; i <= MAX_AXES; i++)
    {
        giAxisStatus[i] = 0; // 电机状态

        giCurrentPos[i] = 0;   // 电机当前位置
        giCurrentSpeed[i] = 0; // 电机当前速度

        giTargetPos[i] = 0;   // 电机目标位置
        giTargetSpeed[i] = 0; // 电机目标速度
    }
    giReentrance = FALSE;
    return;
}

void EnableMachineSequencesTimer(int TimerCycle)
{
    struct itimerval timer;
    struct sigaction stSigAction;

    stSigAction.sa_handler = TerminateApplication;

    sigaction(SIGINT, &stSigAction, NULL);
    sigaction(SIGTERM, &stSigAction, NULL);
    sigaction(SIGABRT, &stSigAction, NULL);
    sigaction(SIGQUIT, &stSigAction, NULL);

    timer.it_interval.tv_sec = 0;
    timer.it_interval.tv_usec = TimerCycle * 1000; // From ms to micro seconds
    timer.it_value.tv_sec = 0;
    timer.it_value.tv_usec = TimerCycle * 1000; // From ms to micro seconds
    cout << "555" << endl;
    return;
}

void TerminateApplication(int iSigNum)
{
    //
    printf("In Terminate Application ...\n");
    giTerminate = 1;
    sigignore(SIGALRM);
    //
    // Wait till other threads exit properly.
    sleep(1);
    return;
}
void BackgroundProcesses()
{
    //
    //	Here will come code for all closing processes
    //
    return;
}

void MachineSequencesTimer(int iSig)
{
    //	ds401.InitAxisData("g13",gConnHndl);
    //	cout << "初始化力传感器成功" <<endl;
    //	lStatus = ds401.ReadStatus() ;
    //	cout << "读取力传感器初始化状态" <<endl;
    /*	if(lStatus & NC_AXIS_ERROR_STOP_MASK)
        {
            ds401.Reset() ;
            sleep(1) ;
            lStatus   = ds401.ReadStatus() ;
            if(lStatus & NC_AXIS_ERROR_STOP_MASK)
            {
                cout << "Axis a1 in Error Stop. Aborting." ;
                exit(0) ;
            }
        } */

    // 以下操作为力传感器校准操作
    // 1.上电后回零操作；2.在初始位置处设置回零和采样截止频率，并旋转力传感器坐标系；3.读取初始位置的roll0和pitch0；
    // 4.移动滚转轴，旋转轴一定距离，记录此时的力传感器示数，滚转角与横滚角角度；5.每一个新的位置计算产生一个G，Lxyz，走10个位置后取平均值
    // 6.计算得出G,Lxyz后，利用GT_Compensation，Func_CoordinateTransformation两个函数补偿FT，并将其旋转到基坐标系即可

    /*	CntsPerForce =  ds401.SendSdoUpload(0x31, 4,0x2040, ds401.GetRef());//力需要除以这个值以后才是真实值

        CntsPerForce =  ds401.SendSdoUpload(0x01, 2,0x2080, ds401.GetRef());//力需要除以这个值以后才是真实值
        cout << "CntsPerForce="<<CntsPerForce <<endl;

        CntsPerForce =  ds401.SendSdoUpload(0x02, 2,0x2080, ds401.GetRef());//力需要除以这个值以后才是真实值
        cout << "CntsPerForce="<<CntsPerForce <<endl;

        CntsPerForce =  ds401.SendSdoUpload(0x03, 2,0x2080, ds401.GetRef());//力需要除以这个值以后才是真实值
        cout << "CntsPerForce="<<CntsPerForce <<endl;

        CntsPerForce =  ds401.SendSdoUpload(0x04, 2,0x2080, ds401.GetRef());//力需要除以这个值以后才是真实值
        cout << "CntsPerForce="<<CntsPerForce <<endl;

    */
    if (giCommand_mode == 16)
    {
        TS_FLAG = 0;
    }
    if (giCommand_execute != 0)
    {
        RCM_Scaling = giCommand_execute;
    }
    if (TS_FLAG == 1)
    {
        return;
    }
    giTimeStamp++; // each time run into this function, time stamp+1;
    if (giTimeStamp >= 0xFFFFFFFE)
    {
        giTimeStamp = 0;
    }
    if (giTerminate == TRUE)
        return;
    if (giReentrance)
    {
        printf("Reentrancy!\n");
        return;
    }
    giReentrance = TRUE; // to enable detection of reentrancy. The flag is cleared at teh end of this function
    mode_State = giCommand_mode;
    if (mode_State != main_state1_1)
    {
        main_state1_1 = mode_State;
        //		SubState_SIL     = 1;
        giSubState2 = 1;
        SIL_count = 0;
        SIL_flag = 0;
        giSubState3 = 1; // 无论调节哪个寄存器，子状态位必须置位1；
    }

    if (giCommand_execute != prev_state1_1)
    {
        giSubState1 = giCommand_execute;
        prev_state1_1 = giSubState1;
        giSubState3 = 1;
        SIL_count = 0;
        SIL_flag = 0;
    }

    switch (mode_State) //
    {
    case eIDLE:
    {
        break;
    }
    case 1: // 点动控制
    {
        step_control();
        break;
    }
    case 3: // X_Y_Z主从跟随程序，比例调节，调节中断函数标志位，来开启中断函数模式,比例通过开始进行调节
    {
        X_Y_Z_scaling_2(); // 初始比例设置为2
        break;
    }
    case 4: // RCM运动学控制进入眼内
    {
        RCM_scaling_2();
        break;
    }
    case 5: // RCM眼外运动
    {
        RCM_scaling_3();
        break;
    }
    case 6: //		RCM运动PVT形式；
    {
        RCM_PVT_motion();
        break;
    }

        //////
        //		case 7:  //		进给轴单独运动
        //		{
        //			RCM_scaling_feed();
        //			break;
        //		}
        /////
    case 8:
    {
        RCM_scaling_mov0();
    }

    case 16: // 退出当前模式
    {

        exit_mode_1();
        break;
    }
    case 100: // 手术结束，将电机停到0位置；
    {
        axis_move_to_0();
        break;
    }
    case 101: // 上电寻零模式
    {
        homing_10000();
        break;
    }
    case 102: // 停机掉电，退出当前模式；
    {
        Exit_mode_16();
    }
    case 103: // ，请先回到，命令16，然后再进入，数据保存相关的模式。
    {
        Date_save_103();
    }

    default:
    {
        break;
    }
    }
    giReentrance = FALSE;
    return;
}

void step_control()
{
    switch (giSubState1) //
    {
    case eIDLE:
    {
        break;
    }
    case Motion_emer: // 第二个寄存器的设置， 第二寄存器设置为1为软急停；//清除分模式指令，不清除总模式指令。
    {
        Emerg_Stop(); // 软急停，快速停机，将所有状态位置0，需要重新开始  //除总状态位以外。（分状态位置0）。
        break;
    }
    case a1_Motion_0: // 单轴离散运动，需要给定轴，位置和速度
    {
        Single_axis_moving(1, giTarPos, giTarSpeed, -1);
        break;
    }
    case a1_Motion_1:
    {
        Single_axis_moving(1, giTarPos, giTarSpeed, 1);
        break;
    }
    case a2_Motion_0:
    {
        Single_axis_moving(2, giTarPos, giTarSpeed, -1);
        break;
    }
    case a2_Motion_1:
    {
        Single_axis_moving(2, giTarPos, giTarSpeed, 1);
        giSubState1 = eIDLE;
        break;
    }
    case a3_Motion_0:
    {
        Single_axis_moving(3, giTarPos, giTarSpeed, -1);
        break;
    }
    case a3_Motion_1:
    {
        Single_axis_moving(3, giTarPos, giTarSpeed, 1);
        break;
    }
    case a4_Motion_0:
    {
        Single_axis_moving(4, giTarPos, giTarSpeed, -1);
        break;
    }
    case a4_Motion_1:
    {
        Single_axis_moving(4, giTarPos, giTarSpeed, 1);
        break;
    }
    case a5_Motion_0:
    {
        Single_axis_moving(5, giTarPos, giTarSpeed, -1);
        break;
    }
    case a5_Motion_1:
    {
        Single_axis_moving(5, giTarPos, giTarSpeed, 1);
        break;
    }
    case a6_Motion_0:
    {
        Single_axis_moving(6, giTarPos, giTarSpeed, -1);
        break;
    }
    case a6_Motion_1:
    {
        Single_axis_moving(6, giTarPos, giTarSpeed, 1);
        break;
    }
        //
        //		The default case. Should not happen, the user can implement error handling.
        //
    case giInit_motor: // 将轴的错误清零，以便进行下一次操作。
    {
        Init(); // 单轴离散运动函数  //初始化指令。
        break;
    }
    default:
    {
        break;
    }
    }
}

int Emerg_Stop()
{ // emergency stop
    for (int i = 1; i < MAX_AXES; i++)
    {
        stSingleDefault.fDeceleration = 0.008 * 10000000; // let axes stop immediately
        cAxis[i].SetDefaultParams(stSingleDefault);
        cout << "123" << endl;
        giAxisStatus[i] = cAxis[i].ReadStatus();
        if ((giAxisStatus[i] & NC_AXIS_CONTINUOUS_MOTION_MASK) || (giAxisStatus[i] & NC_AXIS_DISCRETE_MOTION_MASK))
        {
            cAxis[i].Stop(MC_ABORTING_MODE);
        }

        cout << "234" << endl;

        stSingleDefault.fDeceleration = 0.0010 * 10000000; // set to the normal value
        cAxis[i].SetDefaultParams(stSingleDefault);
    }
    giSubState1 = eIDLE;
    printf("Axes stoped emergencyly!\n");
    giCommand_clear(); // 执行状态清零函数。

    return 1;
}

void giCommand_clear()
{
    MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_IN mbus_write_in_command_clear;   // mdbus write holding registers  table in
    MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_OUT mbus_write_out_command_clear; // mdbus write holding registers  table out
    mbus_write_in_command_clear.startRef = 1;                              // index of start write modbus register.
    mbus_write_in_command_clear.refCnt = 1;                                // number of indexes to write
    mbus_write_in_command_clear.regArr[0] = 0;                             // 将子状态位清0，将执行状态清零。
    MMC_MbusWriteHoldingRegisterTable_wrapper(                             // 烧录驱动器表格封装————函数  Modbud写保持寄存器封装函数。
        &mbus_write_in_command_clear,
        &mbus_write_out_command_clear);
    printf("1111\n");
    return;
}

int Single_axis_moving(int Axis, int TarPos, float TarSpeed, int Dirctions)
{ // 电机离散运动指令 //给定速度
    int rc = 0;
    int Next_time_position;
    switch (giSubState2)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        if ((giAxisStatus[Axis]) & NC_AXIS_ERROR_STOP_MASK)
        {
            cAxis[Axis].Reset();
        }
        if (cAxis[Axis].ReadStatus() & NC_AXIS_DISABLED_MASK)
        {
            cAxis[Axis].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            cAxis[Axis].PowerOn();
        }
        MMC_GetStatusRegisterCmd(gConnHndl, Axis, &StatusIN, &StatusOUT); // 检测硬件限位
        int MotorLimit = StatusOUT.uiStatusRegister;
        int MotorCurPos = int(cAxis[Axis].GetActualPosition()); // 获取当前位置
        Next_time_position = MotorCurPos + Dirctions * TarPos;
        if ((Next_time_position > 200000) | (Next_time_position < -200000))
        {
            cAxis[Axis].Stop(MC_ABORTING_MODE);
        }

        if (MotorLimit & 0x0001)
        { // 当前位置在正限位开关处
            if ((Next_time_position > MotorCurPos) && (TarSpeed > 0))
            {
                if (cAxis[Axis].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
                {
                    rc = cAxis[Axis].MoveAbsolute(Next_time_position, TarSpeed,
                                                  MC_BUFFERED_MODE);
                }
            }
            else
            {
                if ((giAxisStatus[Axis] & NC_AXIS_CONTINUOUS_MOTION_MASK) || (giAxisStatus[Axis] & NC_AXIS_DISCRETE_MOTION_MASK))
                {
                    rc = 1;
                    printf("Reverse Limit Reached!\n");
                }
            }
        }
        else if (MotorLimit & 0x0002)
        { // 到达负限位处，

            if ((Next_time_position < MotorCurPos) && (TarSpeed > 0))
            { // move to the positive direction
                if (cAxis[Axis].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
                {
                    rc = cAxis[Axis].MoveAbsolute(Next_time_position, TarSpeed,
                                                  MC_BUFFERED_MODE);
                }
            }
            else
            { // cannot move to the forward direction any more
                if ((giAxisStatus[Axis] & NC_AXIS_CONTINUOUS_MOTION_MASK) || (giAxisStatus[Axis] & NC_AXIS_DISCRETE_MOTION_MASK))
                {

                    rc = 1;
                    printf("Forward Limit Reached!\n");
                }
            }
        }
        else
        {
            if (cAxis[Axis].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                rc = cAxis[Axis].MoveAbsolute(Next_time_position, TarSpeed, MC_BUFFERED_MODE);
            }
        }
        giSubState2 = eSubState_SM1_2;
        break;
    }
    case eSubState_SM1_2:
    {
        if (cAxis[Axis].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
        {
            giSubState2 = eSubState_SM1_3;
        }
        break;
    }
    case eSubState_SM1_3:
    {
        giSubState1 = eIDLE;
        giSubState2 = eIDLE;
        break;
    }
    default:
    {
        break;
    }
    }

    if (rc == 1)
    {
        return 1;
    }
    else
    {
        return -1;
    }

    return 0;
}

int Init()
{
    for (int i = 1; i < MAX_AXES; i++)
    {
        giAxisStatus[i] = cAxis[i].ReadStatus();
        if (giAxisStatus[i] & NC_AXIS_ERROR_STOP_MASK)
        {
            cAxis[i].Reset();
        }
    }
    printf("Motor initialized!\n");
    if (giCommand_mode == 0)
    {
        Command_clear(); // 全清零
    }
    else
    {
        giCommand_clear(); // 第二位清零
    }
    giSubState1 = eIDLE;
    return 1;
}

void X_Y_Z_scaling_2()
{

    switch (giSubState2) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        SIL_count = 0;
        SIL_count_T = 0;
        // RCM 计算
        count_robot_1_01 = cAxis[1].GetActualPosition();
        count_robot_1_02 = cAxis[2].GetActualPosition();
        count_robot_1_03 = cAxis[3].GetActualPosition(); // X对应D3是相反的
        count_robot_1_04 = cAxis[4].GetActualPosition();
        count_robot_1_05 = cAxis[5].GetActualPosition();
        count_robot_1_06 = cAxis[6].GetActualPosition();

        Robot_1_count_to_angle(count_robot_1_01, count_robot_1_02, count_robot_1_03, count_robot_1_04, count_robot_1_05, count_robot_1_06, angle_robot_1);
        Robot_1_forward_solution(*angle_robot_1, *(angle_robot_1 + 1), *(angle_robot_1 + 2), *(angle_robot_1 + 3), *(angle_robot_1 + 4), 0, 0, 0, RCM);
        Robot_1_forward_solution(*angle_robot_1, *(angle_robot_1 + 1), *(angle_robot_1 + 2), *(angle_robot_1 + 3), *(angle_robot_1 + 4), *(angle_robot_1 + 5), 0, 0, desired_position_last_robot_1);
        origin_position_x = *desired_position_last_robot_1;
        origin_position_y = *(desired_position_last_robot_1 + 1);
        origin_position_z = *(desired_position_last_robot_1 + 2);
        RCM_x_1 = *RCM;
        RCM_y_1 = *(RCM + 1);
        RCM_z_1 = *(RCM + 2);
        Robot_1_forward_solution(*angle_robot_1, *(angle_robot_1 + 1), *(angle_robot_1 + 2), *(angle_robot_1 + 3), *(angle_robot_1 + 4), 12.5, 0, 0, eyeball_position_1);
        Ball_center_x_1 = *eyeball_position_1;
        Ball_center_y_1 = *(eyeball_position_1 + 1);
        Ball_center_z_1 = *(eyeball_position_1 + 2);
        Robot_1_inverse_solution(RCM_x_1,RCM_y_1,RCM_z_1,origin_position_x,origin_position_y,origin_position_z, angle_inverse_robot_1);
        Robot_1_angle_to_count (*angle_inverse_robot_1, *(angle_inverse_robot_1 + 1), *(angle_inverse_robot_1 + 2), *(angle_inverse_robot_1 + 3), *(angle_inverse_robot_1 + 4), *(angle_inverse_robot_1 + 5), count_robot_1);
        cout << "origin_position_x=" << origin_position_x << endl;
        cout << "origin_position_y=" << origin_position_y << endl;
        cout << "origin_position_z=" << origin_position_z << endl;

        cout << "RCM_x_1=" << RCM_x_1 << endl;
        cout << "RCM_y_1=" << RCM_y_1 << endl;
        cout << "RCM_z_1=" << RCM_z_1 << endl;

        cout << "Ball_center_x_1=" << Ball_center_x_1 << endl;
        cout << "Ball_center_y_1=" << Ball_center_y_1 << endl;
        cout << "Ball_center_z_1=" << Ball_center_z_1 << endl;

        cout << "inverse_1=" << *angle_inverse_robot_1<<","<<*(angle_inverse_robot_1+1)<<","<<*(angle_inverse_robot_1+2)<<","<<*(angle_inverse_robot_1+3)<<","<<*(angle_inverse_robot_1+4)<<","<<*(angle_inverse_robot_1+5) << endl;
        cout << "inverse_count_1=" << *count_robot_1<<","<<*(count_robot_1+1)<<","<<*(count_robot_1+2)<<","<<*(count_robot_1+3)<<","<<*(count_robot_1+4)<<","<<*(count_robot_1+5) << endl;
        cout << "current_count_1=" << count_robot_1_01<<","<<count_robot_1_02<<","<<count_robot_1_03<<","<<count_robot_1_04<<","<<count_robot_1_05<<","<<count_robot_1_06 << endl;



        //        //			for (int i=1; i<20;i++){
        //				count_robot_1_01=1000*i;
        //				count_robot_1_02=3500*i;
        //				count_robot_1_03=1430*i;
        //				count_robot_1_04=12000*i;
        //				count_robot_1_05=41*i;
        //				count_robot_1_06=0;
        // 				Robot_1_count_to_angle(count_robot_1_01,count_robot_1_02,count_robot_1_03,count_robot_1_04,count_robot_1_05,count_robot_1_06,angle_robot_1);
        // 			    Robot_1_forward_solution(*angle_robot_1,*(angle_robot_1+1),*(angle_robot_1+2),*(angle_robot_1+3),*(angle_robot_1+4),0,0,0,desired_position_last_robot_1);
        // 				Robot_1_forward_solution(*angle_robot_1,*(angle_robot_1+1),*(angle_robot_1+2),*(angle_robot_1+3),*(angle_robot_1+4),12.5,0,0,eyeball_position_1);
        // 				Ball_center_x_1=*eyeball_position_1;
        // 				Ball_center_y_1=*(eyeball_position_1+1);
        // 				Ball_center_z_1=*(eyeball_position_1+2);
        // 				double RCM_x_1=*desired_position_last_robot_1;
        // 				double RCM_y_1=*(desired_position_last_robot_1+1);
        // 				double RCM_z_1=*(desired_position_last_robot_1+2);
        // 			    double desired_position_x_robot_1=RCM_x_1;
        // 				double desired_position_y_robot_1=RCM_y_1;
        // 				double desired_position_z_robot_1=RCM_z_1;
        // 				Robot_1_inverse_solution_arc(desired_position_x_robot_1,desired_position_y_robot_1,desired_position_z_robot_1,Ball_center_x_1,Ball_center_y_1,Ball_center_z_1,angle_inverse_robot_1);
        // 				Robot_1_angle_to_count(*angle_inverse_robot_1,*(angle_inverse_robot_1+1),*(angle_inverse_robot_1+2),*(angle_inverse_robot_1+3),*(angle_inverse_robot_1+4),*(angle_inverse_robot_1+5),count_robot_1);
        // 				cout<<"第"<<i<<"次"<<endl;
        // 				cout<<"count_1="<<(count_robot_1_02-*(count_robot_1+1))<<endl;
        // 				cout<<"count_2="<<(count_robot_1_02-*(count_robot_1+1))<<endl;
        // 				cout<<"count_3="<<(count_robot_1_03-*(count_robot_1+2))<<endl;
        // 				cout<<"count_4="<<(count_robot_1_04-*(count_robot_1+3))<<endl;
        // 				cout<<"count_5="<<(count_robot_1_05-*(count_robot_1+4))<<endl;
        ////			 				cout<<"count_6="<<(count_robot_1_06-*(count_robot_1+5))<<endl;
        //
        // 				cout<<"angle_1="<<*angle_robot_1-*angle_inverse_robot_1<<endl;
        // 				cout<<"angle_2="<<*(angle_robot_1+1)-*(angle_inverse_robot_1+1)<<endl;
        // 				cout<<"angle_3="<<*(angle_robot_1+2)-*(angle_inverse_robot_1+2)<<endl;
        // 				cout<<"angle_4="<<*(angle_robot_1+3)-*(angle_inverse_robot_1+3)<<endl;
        // 				cout<<"angle_5="<<*(angle_robot_1+4)-*(angle_inverse_robot_1+4)<<endl;
        // 				cout<<"angle_55="<<*(angle_inverse_robot_1+4)<<endl;
        // 				cout<<"angle_555="<<*(angle_robot_1+4)<<endl;
        // 				cout<<"          "<<endl;
        //			}
        //			Robot_2_count_to_angle(count_robot_2_01,count_robot_2_02,count_robot_2_03,count_robot_2_04,count_robot_2_05,count_robot_2_06,angle_robot_2);
        //			double RCM_position_2[3];
        //
        //			Robot_2_forward_solution(*angle_robot_2,*(angle_robot_2+1),*(angle_robot_2+2),*(angle_robot_2+3),*(angle_robot_2+4),0,0,0,RCM_position_2);
        //
        //			Ball_center_x_2=*RCM_position_2;
        //			Ball_center_y_2=*(RCM_position_2+1);
        //			Ball_center_z_2=*(RCM_position_2+2);
        //			Robot_2_inverse_solution(Ball_center_x_2,Ball_center_y_2,Ball_center_z_2,Ball_center_x_1,Ball_center_y_1,Ball_center_z_1,angle_inverse_robot_2);
        //
        //			Robot_2_angle_to_count(*angle_inverse_robot_2,*(angle_inverse_robot_2+1),*(angle_inverse_robot_2+2),*(angle_inverse_robot_2+3),*(angle_inverse_robot_2+4),*(angle_inverse_robot_2+5),count_robot_2);
        //
        //			cout<<"1="<<*count_robot_2  <<endl;
        //			cout<<"2="<<*(count_robot_2+1)  <<endl;
        //			cout<<"3="<<*(count_robot_2+2)  <<endl;
        //			cout<<"4="<<*(count_robot_2+3)  <<endl;
        //			cout<<"5="<<*(count_robot_2+4)  <<endl;
        //			cout<<"6="<<*(count_robot_2+5)  <<endl;
        //			double angle_robot_21[6];
        //			Robot_2_count_to_angle(*count_robot_2,*(count_robot_2+1),*(count_robot_2+2),*(count_robot_2+3),*(count_robot_2+4),*(count_robot_2+5),angle_robot_21);
        //			Robot_2_forward_solution(*angle_robot_21,*(angle_robot_21+1),*(angle_robot_21+2),*(angle_robot_21+3),*(angle_robot_21+4),13.4,0,0,eyeball_position_2);
        //			Ball_center_x_2=*eyeball_position_2;
        //			Ball_center_y_2=*(eyeball_position_2+1);
        //			Ball_center_z_2=*(eyeball_position_2+2);
        //			cout<<"Ball_center_x_2="<<Ball_center_x_2  <<endl;
        //			cout<<"Ball_center_y_2="<<Ball_center_y_2  <<endl;
        //			cout<<"Ball_center_z_2="<<Ball_center_z_2  <<endl;

        if (XYZ_motor_on == 2)
        {
            giSubState2 = 2;
        }
        else
        {
            giSubState2 = 4;
        }
        Exit_flag = 2;
        RCM_Scaling = 2;
        break;
    }
    case eSubState_SM1_4:
    {

        X_Y_Z_power_on_velocity(); // 使用目标速度模式

        break;
    }
    case eSubState_SM1_2:
    {
        sleep(5);
        giSubState2 = 3;
        break;
    }

    case eSubState_SM1_3:
    {
        cout << "33 333" << endl;
        SIL_flag = 1;
        TS_FLAG = 1;
        giSubState2 = eIDLE;
        break;
    }
    default:
    {
        break;
    }
    }
    return;
}
void X_Y_Z_power_on()
{

    switch (giSubState3) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        X_Y_Z_motor_power_off();
        giSubState3 = 2;
        break;
    }
    case eSubState_SM1_2:
    {
        usleep(100);
        int iCnt = 1;
        for (int i = 1; i < 4; i++)
        {
            if (!cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                cAxis[i].PowerOff();
            }
            if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                iCnt++;
                cout << "cout" << iCnt << endl;
            }
        }
        if (iCnt == 4)
        {
            giSubState3 = eSubState_SM1_3;
        }
        break;
    }
    case eSubState_SM1_3:
    {
        usleep(200);
        int iCnt = 1;
        for (int i = 1; i < 4; i++)
        {
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
        }
        for (int i = 1; i < 4; i++)
        {
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                iCnt++;
            }
        }
        if (iCnt == 4)
        {
            giSubState3 = eSubState_SM1_4;
        }

        break;
    }
    case eSubState_SM1_4:
    {
        usleep(100);
        for (int i = 1; i < 4; i++)
        {
            cAxis[i].SetUser607A(0.0); // s什么意思;
            cAxis[i].SetBoolParameter(2, MMC_UCUSER607A_SRC, 0);
            cAxis[i].PowerOn();
        }
        giSubState3 = eIDLE;
        giSubState2 = 2;
        break;
    }

    default:
    {
        break;
    }
    }
    return;
}

void X_Y_Z_power_on_velocity()
{
    switch (giSubState3) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        X_Y_Z_motor_power_off();
        giSubState3 = eSubState_SM1_2;
        break;
    }
    case eSubState_SM1_2:
    {
        usleep(100);
        giSubState3 = eSubState_SM1_3;
        break;
    }
    case eSubState_SM1_3:
    {
        cout << "222222" << endl;
        int iCnt = 1;
        for (int i = 1; i < MAX_AXES; i++)
        {
            cAxis[i].SetBoolParameter(0, MMC_UCUSER60FF_SRC, 0); // 使用目标速度指令
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_VELOCITY_MODE);
        }
        sleep(1);
        for (int i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_VELOCITY_MODE)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState3 = eSubState_SM1_4;
        }

        break;
    }
    case eSubState_SM1_4:
    {
        cout << "44444" << endl;
        sleep(1);
        int iCnt = 1;
        for (int i = 1; i < MAX_AXES; i++)
        {
            //			int mm=cAxis[i].GetActualPosition();
            cAxis[i].SetUser60FF(0); // 将当前位置设置成成0
            cAxis[i].SetBoolParameter(2, MMC_UCUSER60FF_SRC, 0);
            //				cAxis[i].PowerOn();

            if ((cAxis[i].ReadStatus()) & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
            else
            {
                cAxis[i].PowerOn();
                sleep(1);
            }
        }
        if (iCnt == MAX_AXES)
        {
            cout << "111111111" << endl;
            giSubState3 = eSubState_SM1_5;
        }
        break;
    }
    case eSubState_SM1_5:
    {
        cout << "轴1-12的速度模式设置完毕" << endl;
        giSubState3 = eIDLE;
        giSubState2 = 2;
        XYZ_motor_on = 2;

        break;
    }
    default:
    {
        break;
    }
    }

    return;
}

void X_Y_Z_motor_power_off()
{
    sleep(0.5);
    for (int i = 1; i < MAX_AXES; i++)
    {
        giAxisStatus[i] = cAxis[i].ReadStatus();
        if (!(giAxisStatus[i] & NC_AXIS_ERROR_STOP_MASK) && !(giAxisStatus[i] & NC_AXIS_DISABLED_MASK))
        {
            cAxis[i].PowerOff();
            sleep(1);
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标速度指令
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
        }
    }
    sleep(0.5);
    return;
}
void RCM_scaling_2()
{
    switch (giSubState2) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        if (RCM_motor_on == 2)
        {
            giSubState2 = 2;
            // X_Y_Z_power_on_velocity(); //使用目标速度模式
        }
        else
        {
            giSubState2 = eSubState_SM1_4;
        }
        Exit_flag = 3;
        RCM_Scaling = 2;
        break;
    }
    case eSubState_SM1_4:
    {
        RCM_power_on_velocity(); // 使用目标速度模式
        break;
    }
    case eSubState_SM1_2:
    {
        usleep(100);
        giSubState2 = 3;
        break;
    }
    case eSubState_SM1_3:
    {
        SIL_flag = 2;
        TS_FLAG = 1;
        giSubState2 = eIDLE;
        break;
    }
    default:
    {
        break;
    }
    }
    return;
}

void RCM_power_on()
{
    switch (giSubState3) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        RCM_motor_power_off();
        giSubState3 = 2;
        break;
    }
    case eSubState_SM1_2:
    {
        usleep(100);
        int iCnt = 1;
        for (int i = 4; i < 7; i++)
        {
            if (!cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                cAxis[i].PowerOff();
            }
            if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                iCnt++;
                cout << "cout" << iCnt << endl;
            }
        }
        if (iCnt == 4)
        {
            giSubState3 = eSubState_SM1_3;
        }
        break;
    }
    case eSubState_SM1_3:
    {
        usleep(200);
        int iCnt = 1;
        for (int i = 4; i < 7; i++)
        {
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
        }
        for (int i = 4; i < 7; i++)
        {
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                iCnt++;
            }
        }
        if (iCnt == 4)
        {
            giSubState3 = eSubState_SM1_4;
        }

        break;
    }
    case eSubState_SM1_4:
    {
        usleep(100);
        for (int i = 4; i < 7; i++)
        {
            cAxis[i].SetUser607A(0.0); // s什么意思;
            cAxis[i].SetBoolParameter(2, MMC_UCUSER607A_SRC, 0);
            cAxis[i].PowerOn();
        }
        giSubState3 = eIDLE;
        giSubState2 = 2;
        break;
    }

    case eSubState_SM1_5:
    {
        giSubState3 = eSubState_SM1_4;
    }
    default:
    {
        break;
    }
    }
    return;
}

void RCM_motor_power_off()
{
    for (int i = 4; i < MAX_AXES; i++)
    {
        if (!(cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK))
            cAxis[i].PowerOff();
    }
    return;
}

void RCM_scaling_3()
{
    switch (giSubState2) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        RCM_power_on();
        Exit_flag = 3;
        RCM_Scaling = 2;

        break;
    }
    case eSubState_SM1_2:
    {
        usleep(100);
        giSubState2 = 3;
        break;
    }
    case eSubState_SM1_3:
    {
        SIL_flag = 5;
        TS_FLAG = 1;
        giSubState2 = eIDLE;
        break;
    }
    default:
    {
        break;
    }
    }
    return;
}

void RCM_PVT_motion()
{
    switch (giSubState1) //
    {
    case eIDLE:
    {
        // Emerg_Stop();//pvt不断循环时使用
        break;
    }
    case 1:
    {
        PVT_RCM_INint();
        break;
    }
    case 2:
    {

        break;
    }
    case 3:
    {

        break;
    }

    case Motion_emer: // 第二个寄存器的设置， 第二寄存器设置为1为软急停；//清除分模式指令，不清除总模式指令。
    {
        Emerg_Stop(); // 软急停，快速停机，将所有状态位置0，需要重新开始  //除总状态位以外。（分状态位置0）。
        break;
    }
    default:
    {
        break;
    }
    }
    return;
}

void PVT_RCM_INint()
{
    int i;
    switch (giSubState2)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        cout << "轴组运动" << endl;
        sleep(1);
        //			RCM_Vector.GroupDisable();
        RCM_motor_power_off();
        giSubState2 = eSubState_SM1_3;
        break;
    }
    case eSubState_SM1_2:
    {
        int iCnt = 0;
        for (i = 4; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                iCnt++;
                cout << "cout" << iCnt << endl;
            }
        }
        if (iCnt == 3)
        {
            giSubState2 = eSubState_SM1_3;
        }
        break;
    }

    case eSubState_SM1_3:
    {

        for (i = 4; i < MAX_AXES; i++)
        {
            sleep(1);
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
            if (cAxis[i].GetOpMode() != OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            }
        }
        Exit_flag = 1;
        giSubState2 = eSubState_SM1_4;
        break;
    }

    case eSubState_SM1_4:
    {

        int iCnt = 0;
        for (i = 4; i < MAX_AXES; i++)
        {
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                iCnt++;
            }
        }
        if (iCnt == 3)
        {
            giSubState2 = eSubState_SM1_5;
        }
        break;
    }
    case 5:
    {
        cAxis[4].PowerOn();
        cAxis[5].PowerOn();
        cAxis[6].PowerOn();
        giSubState2 = eSubState_SM1_6;
        break;
    }
    case eSubState_SM1_6:
    {
        int iCnt = 0;
        for (i = 4; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == 3)
        {
            giSubState2 = eSubState_SM1_7;
        }
        break;
    }
    case eSubState_SM1_7:
    {
        cAxis[4].MoveAbsolute(114753, 8000, MC_ABORTING_MODE);
        cAxis[5].MoveAbsolute(55151, 4000, MC_ABORTING_MODE);
        cAxis[6].MoveAbsolute(0, 1000, MC_ABORTING_MODE);
        giSubState2 = eSubState_SM1_8;
        break;
    }
    case eSubState_SM1_8:
    {

        int iCnt = 0;
        for (i = 4; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == 3)
        {
            giSubState2 = eSubState_SM1_9;
        }
        break;
    }
    case eSubState_SM1_9:
    {
        RCM_Vector.GroupDisable();
        RCM_Vector.UnloadPTTable(PTReference);
        PTReference = RCM_Vector.InitPTTable(1700, 4, 0, 0, 1, 3, MC_ACS_COORD); // ；可包含的最大点数；
        RCM_Vector.GroupEnable();
        cout << "PVT 通道初始化没有问题" << endl;
        cout << "1没有问题" << endl;
        for (int i = 0; i < 4; i++)
        {
            for (int j = 0; j < 60; j++)
            {
                dTable1[j] = RCMtable[j + 60 * i];
            }
            cout << "4没有问题" << endl;
            RCM_Vector.AppendPTPoints(PTReference, dTable1, RCMPoints2, 1, 1);
        }
        RCM_Vector.MovePT(PTReference, MC_ACS_COORD);
        cout << "已经运动开始添加新的表格" << endl;
        giSubState2 = eSubState_SM1_10;
        break;
    }

    case eSubState_SM1_10:
    {
        int iCnt = 0;
        sleep(1);
        for (i = 4; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == 3)
        {
            giSubState2 = eSubState_SM1_11;
        }
        break;
    }

    case eSubState_SM1_11:
    {

        RCM_Vector.UnloadPTTable(PTReference);

        RCM_Vector.GroupDisable();

        //		All_motor_power_off();
        RCM_motor_power_off(); // 原代码
        giSubState2 = eIDLE;   // 原代码
        cout << "RCMPTV运动完成" << endl;
        // giSubState2=9;//使pvt不断循环
        break;
    }

    default:
    {
        break;
    }
    }
    return;
}

void exit_mode_1()
{
    X_Y_Z_motor_power_off();

    switch (Exit_flag) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        //	Exit_mode_16();
        break;
    }
    case eSubState_SM1_2:
    {
        //	 X_Y_Z_Exit_mode_16();
        //    Exit_mode_16();
        break;
    }
    case eSubState_SM1_3:
    {
        //	RCM_Exit_mode_16();
        break;
    }
    default:
    {
        break;
    }
    }
    return;
}

void Exit_mode_16()
{

    switch (giSubState2) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        All_motor_power_off();
        int iCnt = 1;
        for (int i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_2;
        }
        break;
    }
    case eSubState_SM1_2:
    {
        RCM_Vector.GroupDisable();
        int i = 1;
        i++;
        if (i == 2)
        {
            cout << "Exit_flag=" << Exit_flag << endl;
            cout << "1111111111" << Exit_flag << endl;
        }
        for (i = 1; i < MAX_AXES; i++)
        {
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
        }
        giSubState2 = 3;
        break;
    }
    case eSubState_SM1_3:
    {
        int i;
        int iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {

            if (cAxis[i].GetOpMode() != OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            }
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                iCnt++;
            }
        }

        if (iCnt == MAX_AXES)
        {
            giSubState2 = eIDLE;

            if (mode_State == 102)
            {
                giTerminate = 1;
            }
        }

        break;
    }
    default:
    {
        break;
    }
    }

    return;
}

void Date_save_103()
{

    switch (giSubState2) //
    {
    case eIDLE:
    {
        mode_State = 16;
        break;
    }
    case 1:
    {
        // cout<<"开始输出RCM_x_1"<<endl;
        ofstream outFile("TEST_end_x_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_end_x_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕end_x_1" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 2:
    {
        // cout<<"开始输出RCM_y_1"<<endl;
        ofstream outFile("TEST_end_y_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_end_y_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕end_y_1" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 3:
    {
        // cout<<"开始输出RCM_z_1"<<endl;
        ofstream outFile("TEST_end_z_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_end_z_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕end_z_1" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 4:
    {
        // cout<<"开始输出FORCE_X_2"<<endl;
        ofstream outFile("TEST_FORCE_X_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_Force_X_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕FORCE_X_1" << endl;
        // mode_State=16;
        giSubState2++;
        break;
    }
    case 5:
    {
        // cout<<"开始输出FORCE_Y_2"<<endl;
        ofstream outFile("TEST_FORCE_Y_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_Force_Y_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕FORCE_Y_1" << endl;
        // mode_State=16;
        giSubState2++;
        break;
    }
    case 6:
    {
        // cout<<"开始输出u_X_2"<<endl;
        ofstream outFile("TEST_u_X_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_u_X_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕u_X_1" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 7:
    {
        // cout<<"开始输出u_Y_2"<<endl;
        ofstream outFile("TEST_u_Y_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_u_Y_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕u_Y_1" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 8:
    {
        // cout<<"开始输出delta_X_2"<<endl;
        ofstream outFile("TEST_delta_X_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_position_theory_X_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕delta_X_1" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 9:
    {
        // cout<<"开始输出delta_Y_2"<<endl;
        ofstream outFile("TEST_delta_Y_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_position_theory_Y_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕delta_Y_1" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 10:
    {
        // cout<<"开始输出velocity_X_2"<<endl;
        ofstream outFile("TEST_velocity_X_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_velocity_X_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕velocity_X_1" << endl;
        giSubState2++;
        break;
    }
    case 11:
    {
        // cout<<"开始输出velocity_Y_2"<<endl;
        ofstream outFile("TEST_velocity_Y_1.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_velocity_Y_1[i] << ",";
        }
        outFile.close();
        cout << "输出完毕velocity_Y_1" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 12:
    {
        // cout<<"开始输出velocity_Y_2"<<endl;
        ofstream outFile("TEST_K_f_x.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_K_f_x[i] << ",";
        }
        outFile.close();
        cout << "输出完毕K_f_x" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 13:
    {
        // cout<<"开始输出velocity_Y_2"<<endl;
        ofstream outFile("TEST_K_i_x.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_K_i_x[i] << ",";
        }
        outFile.close();
        cout << "输出完毕K_i_x" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 14:
    {
        // cout<<"开始输出velocity_Y_2"<<endl;
        ofstream outFile("TEST_K_f_y.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_K_f_y[i] << ",";
        }
        outFile.close();
        cout << "输出完毕K_f_y" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2++;
        break;
    }
    case 15:
    {
        // cout<<"开始输出velocity_Y_2"<<endl;
        ofstream outFile("TEST_K_i_y.txt");
        // cout<<"开始输出0"<<endl;

        for (int i = 0; i < 2400; i++)
        {
            outFile << Vector_K_i_y[i] << ",";
        }
        outFile.close();
        cout << "输出完毕K_i_y" << endl;
        // cout<<"进入状态2"<<endl;
        giSubState2 ++;
        break;
    }
    case 16:
        {
            // cout<<"开始输出velocity_Y_2"<<endl;
            ofstream outFile("TEST_el_x.txt");
            // cout<<"开始输出0"<<endl;

            for (int i = 0; i < 2400; i++)
            {
                outFile << Vector_el_x[i] << ",";
            }
            outFile.close();
            cout << "输出完毕el_x" << endl;
            // cout<<"进入状态2"<<endl;
            giSubState2 ++;
            break;
        }
    case 17:
        {
            // cout<<"开始输出velocity_Y_2"<<endl;
            ofstream outFile("TEST_el_y.txt");
            // cout<<"开始输出0"<<endl;

            for (int i = 0; i < 2400; i++)
            {
                outFile << Vector_el_y[i] << ",";
            }
            outFile.close();
            cout << "输出完毕el_y" << endl;
            // cout<<"进入状态2"<<endl;
            giSubState2 = 0;
            break;
        }
    default:
    {
        break;
    }
    }
    return;
}

void X_Y_Z_Exit_mode_16()
{
    switch (giSubState2) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        giSubState2 = 2;
        //				int iCnt=1;
        //				int i=1;
        //				i++;
        //				if (i==2){
        //				cout<<"Exit_flag="<<Exit_flag<<endl;
        //				}
        //				for (i = 1; i < 4; i++) {
        //
        //					usleep(100);
        //					giAxisStatus[i] = cAxis[i].ReadStatus();
        //					if(!(giAxisStatus[i] & NC_AXIS_ERROR_STOP_MASK) && !(giAxisStatus[i]& NC_AXIS_DISABLED_MASK)){
        //						cAxis[i].PowerOff();
        //					}
        //					if(giAxisStatus[i]& NC_AXIS_DISABLED_MASK){
        //						iCnt++;
        //					}
        //				}
        //				if(iCnt == 4)
        //				{
        //					giSubState2=2;
        //				}
        break;
    }
    case eSubState_SM1_2:
    {
        sleep(1);
        for (int i = 1; i < 4; i++)
        {
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
        }
        giSubState2 = eSubState_SM1_3;
        break;
    }
    case eSubState_SM1_3:
    {
        sleep(1);
        int i;
        int iCnt = 1;
        for (i = 1; i < 4; i++)
        {
            if (cAxis[i].GetOpMode() != OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            }
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                iCnt++;
            }
        }
        if (iCnt == 4)
        {
            giSubState2 = eIDLE;
            XYZ_motor_on = 1;
        }
        break;
    }

    default:
    {
        break;
    }
    }

    return;
}

void RCM_Exit_mode_16()
{

    switch (giSubState2) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        giSubState2 = eSubState_SM1_2;
        //				int iCnt=1;
        //				for (int i = 4; i < 7; i++) {
        //			//		printf("i=\n");
        //					usleep(100);
        //					giAxisStatus[i] = cAxis[i].ReadStatus();
        //					if(!(giAxisStatus[i] & NC_AXIS_ERROR_STOP_MASK) && !(giAxisStatus[i]& NC_AXIS_DISABLED_MASK)){
        //						cAxis[i].PowerOff();
        //					}
        //					if(giAxisStatus[i]& NC_AXIS_DISABLED_MASK){
        //						iCnt++;
        //					}
        //					cout<<"iCnt="<<iCnt<<endl;
        //				}
        //
        //				if(iCnt == 4)
        //				{
        //					giSubState2=eSubState_SM1_2;
        //				}
        break;
    }
    case eSubState_SM1_2:
    {
        sleep(2);
        int iCnt = 1;
        for (int i = 4; i < 7; i++)
        {
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            iCnt++;
        }
        if (iCnt == 4)
        {
            giSubState2 = eSubState_SM1_3;
        }
        break;
    }
    case eSubState_SM1_3:
    {
        sleep(1);
        int i;
        int iCnt = 1;
        for (i = 4; i < 7; i++)
        {
            if (cAxis[i].GetOpMode() != OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            }
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                iCnt++;
            }
        }
        cout << "iCnt=" << iCnt << endl;
        if (iCnt == 4)
        {
            giSubState2 = eIDLE;
            cout << "完成=" << iCnt << endl;
            RCM_motor_on = 1;
        }
        break;
    }

    default:
    {
        break;
    }
    }
    return;
}

void axis_move_to_0()
{

    switch (giSubState2)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        Exit_flag = 1;
        // giSubState2=eSubState_SM1_3;
        All_motor_power_on();
        break;
    }

    case eSubState_SM1_3:
    {
        cout << "3333" << endl;
        sleep(1);
        int i;
        int iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_7;
        }
        break;
    }
    // 进给轴先退到0位置，Z轴退到零位值；
    case eSubState_SM1_7:
    {
        cout << "777" << endl;
        cAxis[5].MoveAbsolute(0.0, 8000, MC_BUFFERED_MODE);
        giSubState2 = eSubState_SM1_8;
        break;
    }
    case eSubState_SM1_8:
    {
        int iCnt = 1;
        if (cAxis[5].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
        {
            iCnt++;
            cout << "iCnt=" << iCnt << endl;
        }
        if (iCnt == 2)
        {
            giSubState2 = eSubState_SM1_9;
        }
        break;
    }
    case eSubState_SM1_9:
    {
        cout << "999" << endl;
        cAxis[1].MoveAbsolute(-40000.0, 4000, MC_BUFFERED_MODE);
        giSubState2 = eSubState_SM1_10;
        break;
    }

    case eSubState_SM1_10:
    {

        int iCnt = 1;
        if (cAxis[1].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
        {
            iCnt++;
        }
        if (iCnt == 2)
        {
            giSubState2 = eSubState_SM1_4;
        }
        break;
    }

    case eSubState_SM1_4:
    {
        cAxis[1].MoveAbsolute(0.0, 15000, MC_BUFFERED_MODE);
        cAxis[2].MoveAbsolute(0.0, 15000, MC_BUFFERED_MODE);
        cAxis[3].MoveAbsolute(0.0, 15000, MC_BUFFERED_MODE);
        cAxis[4].MoveAbsolute(0.0, 8000, MC_BUFFERED_MODE);
        cAxis[6].MoveAbsolute(0.0, 1000, MC_BUFFERED_MODE);
        giSubState2 = eSubState_SM1_5;
        break;
    }
    case eSubState_SM1_5:
    {

        int i;
        int iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_6;
        }
        break;
    }
    case eSubState_SM1_6:
    {
        cout << "寻零完毕" << endl;
        All_motor_power_off();
        giSubState2 = eIDLE;
        break;
    }

    default:
    {
        break;
    }
    }
    return;
}

void All_motor_power_on()
{
    int iCnt;
    switch (giSubState3)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        cout << "1111" << endl;
        //				RCM_Vector.GroupDisable();
        All_motor_power_off();
        int iCnt = 1;
        for (int i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState3 = eSubState_SM1_3;
        }
        break;
    }
    case eSubState_SM1_2:
    {
        int i = 1;
        i++;
        if (i == 2)
        {
            cout << "所有电机移动到零位" << Exit_flag << endl;
        }
        for (i = 1; i < MAX_AXES; i++)
        {
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
        }
        giSubState3 = 3;
        break;
    }
    case eSubState_SM1_3:
    {
        int i;
        int iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {

            if (cAxis[i].GetOpMode() != OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            }
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            RCM_motor_on = 0;
            XYZ_motor_on = 0;
            ALL_motor_on = 2;
            giSubState3 = eSubState_SM1_4;
        }
        break;
    }
    case eSubState_SM1_4:
    {
        iCnt = 1;
        for (int i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
            else
            {
                cAxis[i].PowerOn();
            }
        }
        if (iCnt == MAX_AXES)
        {
            cout << "所有电机上电" << endl;
            giSubState3 = eIDLE;
            giSubState2 = 3;
        }
        break;
    }

    default:
    {
        break;
    }
        return;
    }

    return;
}

void homing_10000()
{
    int i, iCnt;
    switch (giSubState2)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        for (i = 1; i < MAX_AXES; i++)
        {
            if (!(cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK))
                cAxis[i].PowerOff();
        }
        giSubState2 = eSubState_SM1_2;
        break;
    }
    case eSubState_SM1_2:
    {
        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                iCnt++;
            }
        }

        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_3;
        }
        break;
    }
    case eSubState_SM1_3:
    {
        cout << "3" << endl;
        for (i = 1; i < MAX_AXES; i++)
        {
            cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
            if (cAxis[i].GetOpMode() != OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_POSITION_MODE);
                cAxis[i].SetBoolParameter(0, MMC_UCUSER607A_SRC, 0); // 使用目标位置指令
            }
        }
        giSubState2 = eSubState_SM1_4;
        break;
    }
    case eSubState_SM1_4:
    {

        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_POSITION_MODE)
            {
                iCnt++;
            }
        }
        cout << "4" << endl;
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_5;
        }
        break;
    }

    case eSubState_SM1_5:
    {
        cout << "5" << endl;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
                cAxis[i].PowerOn();
        }
        giSubState2 = eSubState_SM1_6;
        break;
    }
    case eSubState_SM1_6:
    {

        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_7;
        }

        break;
    }

    case eSubState_SM1_7:
    {
        for (i = 1; i < 5; i++)
        {
            cAxis[i].MoveAbsolute(10000.0, 2000, MC_ABORTING_MODE);
        }
        cAxis[6].MoveAbsolute(5000.0, 1000, MC_ABORTING_MODE);
        giSubState2 = eSubState_SM1_8;
        break;
    }

    case eSubState_SM1_8:
    {

        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if ((cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK))
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            for (i = 1; i < MAX_AXES; i++)
            {
                //	cAxis[i].PowerOff() ;
            }
            giSubState2 = eSubState_SM1_9;
        }

        break;
    }

    case eSubState_SM1_9:
    {
        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_10;
        }
        break;
    }

    case eSubState_SM1_10:
    {

        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].GetOpMode() != OPM402_HOMING_MODE)
            {
                cAxis[i].SetOpMode(OPM402_HOMING_MODE);
            }
        }
        giSubState2 = eSubState_SM1_11;
        break;
    }

    case eSubState_SM1_11:
    {
        usleep(100);
        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].GetOpMode() == OPM402_HOMING_MODE)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_12;
        }
        break;
    }

    case eSubState_SM1_12:
    {

        //				for (i =1 ; i < MAX_AXES ; i++)
        //				{
        //					if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
        //						cAxis[i].PowerOn() ;
        //				}
        giSubState2 = eSubState_SM1_13;
        break;
    }

    case eSubState_SM1_13:
    {

        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_14;
        }

        break;
    }

    case eSubState_SM1_14:
    {
        stDS402Home.dbPosition = 0;
        stDS402Home.fAcceleration = 100000;
        stDS402Home.fVelocity = 2000;
        stDS402Home.fDistanceLimit = 1000000;
        stDS402Home.fTorqueLimit = 1;
        stDS402Home.eBufferMode = MC_BUFFERED_MODE;

        stDS402Home.uiTimeLimit = 1000000;
        // 临时调用；
        stDS402Home.uiHomingMethod = 33;

        for (i = 1; i < 5; i++)
        {
            cAxis[i].SetDefaultHomeDS402Params(stDS402Home);
            cAxis[i].HomeDS402();
        }
        giSubState2 = eSubState_SM1_15;
        break;
    }

    case eSubState_SM1_15:
    {
        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            giSubState2 = eSubState_SM1_16;
        }
        break;
    }

    case eSubState_SM1_16:
    {
        stDS402Home.dbPosition = 0;
        stDS402Home.fAcceleration = 100000;
        stDS402Home.fVelocity = 1000;
        stDS402Home.fDistanceLimit = 1000000;
        stDS402Home.fTorqueLimit = 1;
        stDS402Home.eBufferMode = MC_BUFFERED_MODE;

        stDS402Home.uiTimeLimit = 1000000;
        // 临时调用；
        stDS402Home.uiHomingMethod = 22;
        cAxis[6].SetDefaultHomeDS402Params(stDS402Home);
        cAxis[6].HomeDS402();
        giSubState2 = eSubState_SM1_17;
        break;
    }
    case eSubState_SM1_17:
    {
        if (cAxis[6].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
        {
            giSubState2 = eSubState_SM1_18;
        }
        break;
    }

    case eSubState_SM1_18:
    {
        iCnt = 1;
        for (i = 1; i < MAX_AXES; i++)
        {
            if ((cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK))
            {
                iCnt++;
            }
        }
        if (iCnt == MAX_AXES)
        {
            for (i = 1; i < MAX_AXES; i++)
            {
                cAxis[i].PowerOff();
            }
            giSubState2 = eSubState_SM1_19;
        }
        break;
    }

    case eSubState_SM1_19:
    {
        giSubState2 = eIDLE;
        giSubState1 = eIDLE;
        Exit_flag = 1;
        cout << "寻零结束" << endl;
        break;
    }

    default:
    {
        break;
    }
    }
    return;
}
void MachineSequencesClose()
{
    //
    //	Here will come code for all closing processes
    //
    return;
}

void SILCallBack_RCM_2()
{

    SIL_count++;
    if (SIL_count % 5000 == 0)
    {
        cout << "RCM缩放比为" << RCM_Scaling << endl;
        cout << "	进入到状态3中" << RCM_Scaling << endl;
    }
    switch (SubState_SIL)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        if (Master_motion == 1)
        {
            X_Y_Z_stemp++;
            if (X_Y_Z_stemp == 1)
            {
                double RCM_311, RCM_322, RCM_333, XX1, YY1, ZZ1, RCM_3112, NIhe_1;
                double NHCF2, NHCF3;
                RCM_311 = cAxis[6].GetActualPosition(); //   //旋转轴
                RCM_322 = cAxis[4].GetActualPosition(); // 读取K时刻位置，Count信息
                RCM_333 = cAxis[5].GetActualPosition();
                if (RCM_333 < 10000)
                {
                    DataArrayStart1[2] = 0;     // 俯仰轴
                    DataArrayStart1[3] = 10000; // 进给轴
                    DataArrayStart1[1] = 0;     // 偏转轴
                    singal_motion = 2;
                }
                else
                {
                    for (int i = 1; i < 4; i++)
                    {
                        speed_T_04[i] = speed_T_03[i];
                        speed_T_03[i] = speed_T_02[i];
                        speed_T_02[i] = speed_T_01[i];
                        speed_T_01[i] = speed_T_1[i];
                        // 滑动取值
                    }
                    // 旋转轴角度值获取
                    RCM_311 = RCM_311 / ration_count; // 偏转轴笛卡尔空间绝对位置,角度值
                    RCM_3112 = PII * RCM_311 / 180;   // 偏转轴弧度值
                    // 俯仰轴轴位移值获取与俯仰轴角度获取
                    RCM_322 = RCM_322 / pitch_count; // 俯仰轴移动距离单位mm
                    // 角度增大方向进行拟合的，根据运动学可知，其在末端形成的是负角度值；都为负的角度值；
                    NHCF2 = RCM_322 * RCM_322;
                    NHCF3 = NHCF2 * RCM_322;
                    NIhe_1 = -1 * (NHp1 * NHCF3 + NHp2 * NHCF2 + NHp3 * RCM_322 + NHp4);
                    // 进给轴关节运动位置
                    RCM_333 = RCM_333 / feed_count;

                    XX1 = -RCM_333 * ((sin(ration_asix_angle) * cos(NIhe_1)) + (cos(ration_asix_angle) * cos(RCM_3112) * sin(NIhe_1))); //  %俯仰轴方向
                                                                                                                                        //  %%%拟合方法求解没有问题。已经解决问题，由于其Z轴方向与Y轴方向与ADAMS相反故添加了----号
                    YY1 = -RCM_333 * sin(RCM_3112) * sin(NIhe_1);                                                                       //     %旋转轴
                    ZZ1 = RCM_333 * ((cos(ration_asix_angle) * cos(NIhe_1)) - (sin(ration_asix_angle) * cos(RCM_3112) * sin(NIhe_1)));  //  %进给轴方向
                    double RCM_add[7] = {0, 0, 0, 0, 0, 0, 0};
                    RCM_add[1] = X_giTarPos - X_global; // T时刻RCM机构位置增量
                    RCM_add[2] = Y_giTarPos - Y_global; // T时刻RCM机构位置增量
                    RCM_add[3] = Z_giTarPos - Z_global; // T时刻RCM机构位置增量

                    /// 计算T时刻笛卡尔空间绝对位移
                    RCM_T[1] = XX1 + RCM_add[3]; // 计算出了T时刻的位置  //2,3电机动作
                    RCM_T[2] = YY1 + RCM_add[1]; // 1,3电机动作
                    RCM_T[3] = ZZ1 + RCM_add[2]; // 在下一刻变为T-1时刻；
                    // 计算T时刻关节位置
                    double aa, bb, cc, bbF2, bbF3, bbF4, NIhe_2;
                    // 进给轴T时刻位置；
                    aa = atan(-RCM_T[2] / (-RCM_T[1] * cos(ration_asix_angle) - sin(ration_asix_angle) * RCM_T[3])); // 下一刻的旋转轴角度      绝对角度
                    // 俯仰轴角度计算，并通过数据拟合计算俯仰轴绝对位置；
                    cc = sqrt(RCM_T[1] * RCM_T[1] + RCM_T[2] * RCM_T[2] + RCM_T[3] * RCM_T[3]);               // 下一刻的进给轴固定杆长           绝对杆长
                    bb = acos((-RCM_T[1] * sin(ration_asix_angle) + RCM_T[3] * cos(ration_asix_angle)) / cc); //
                    bbF2 = bb * bb;
                    bbF3 = bbF2 * bb;
                    bbF4 = bbF2 * bbF2;
                    NIhe_2 = (NHp11 * bbF4 + NHp21 * bbF3 + NHp31 * bbF2 + NHp41 * bb + NHp51); //

                    // 计算各关节位置增量和角度增量
                    RCM_motion[3] = cc - RCM_333;             // 进给轴，位置增量；
                    RCM_motion[2] = NIhe_2 - RCM_322;         // 俯仰轴，位置增量；
                    RCM_motion[1] = aa * 180 / PII - RCM_311; // 偏转轴增量值，角度值

                    /////////////////////////////////////////////下面进行逆运动学填写；
                    speed_T_0[1] = ration_count * RCM_motion[1] / RCM_Scaling / 30 * 1000; //  (X_giTarPos- X_global)/RCM_Scaling/30    ;
                    speed_T_0[2] = pitch_count * RCM_motion[2] / RCM_Scaling / 30 * 1000;
                    speed_T_0[3] = feed_count * RCM_motion[3] / RCM_Scaling / 30 * 1000;
                    speed_T_0[1] = 5 * speed_T_0[1];
                    speed_T_0[3] = 1.25 * speed_T_0[3];
                    sort_max_RCM(speed_T_0[1], speed_T_0[2], speed_T_0[3]);
                    speed_T_0[1] = speed_T_0[1] / 5;
                    speed_T_0[3] = speed_T_0[3] / 1.25;
                    // 均值滤波
                    for (int i = 1; i < 4; i++)
                    {
                        speed_T_1[i] = (speed_T_0[i] + speed_T_01[i] + speed_T_02[i] + speed_T_03[i] + speed_T_04[i]) / 5;
                    }
                    for (int i = 1; i < 4; i++)
                    {
                        DataArrayStart1[i] = speed_T_01[i] + (speed_T_1[i] - speed_T_01[i]) / 10 * X_Y_Z_stemp;
                    }
                    singal_motion = 0;
                }
            }
            else if (X_Y_Z_stemp <= 10)
            {
                if (singal_motion == 2)
                {
                }
                else
                {
                    for (int i = 1; i < 4; i++)
                    {
                        DataArrayStart1[i] = speed_T_01[i] + (speed_T_1[i] - speed_T_01[i]) / 10 * X_Y_Z_stemp;
                    }
                }
            }
        }
        ////进给轴单独运动
        else if (feed_motion == 1)
        {
            X_Y_Z_stemp++;
            if (X_Y_Z_stemp == 1)
            {
                for (int i = 1; i < 2; i++)
                {
                    speed_T_04[i] = speed_T_03[i];
                    speed_T_03[i] = speed_T_02[i];
                    speed_T_02[i] = speed_T_01[i];
                    speed_T_01[i] = speed_T_1[i];
                }
                // XYZ与主手坐标系相对性，对应较好
                speed_T_0[1] = 4000 * (Y_giTarPos - Y_global) / RCM_Scaling / 30 * 1000;

                // 计算
                for (int i = 1; i < 2; i++)
                {
                    speed_T_1[i] = (speed_T_0[i] + speed_T_01[i] + speed_T_02[i] + speed_T_03[i] + speed_T_04[i]) / 5;
                }

                if (speed_T_1[1] > 30000)
                {
                    speed_T_1[1] = 30000;
                }
                else if (speed_T_1[1] < -30000)
                {
                    speed_T_1[1] = -30000;
                }

                // 计算第1ms时的速度，注意此处有递增量
                for (int i = 1; i < 2; i++)
                {
                    DataArrayStart1[3] = speed_T_01[i] + (speed_T_1[i] - speed_T_01[i]) / 10 * X_Y_Z_stemp;
                }
            }
            else if (X_Y_Z_stemp <= 10)
            {
                for (int i = 1; i < 2; i++)
                {
                    DataArrayStart1[3] = speed_T_01[i] + (speed_T_1[i] - speed_T_01[i]) / 10 * X_Y_Z_stemp;
                }
            }
        }

        /// 按钮没有按下
        else
        {
            // cout<<"未运动11"<<endl;
            for (int i = 1; i < 4; i++)
            {
                speed_T_04[i] = 0;
                speed_T_03[i] = 0;
                speed_T_02[i] = 0;
                speed_T_01[i] = 0;
            }

            DataArrayStart1[1] = 0;
            DataArrayStart1[2] = 0;
            DataArrayStart1[3] = 0;
            DataArrayStart1[4] = 0;
            DataArrayStart1[5] = 0;
            DataArrayStart1[6] = 0;
        }
        SubState_SIL = eSubState_SM1_2;
    }
    case eSubState_SM1_2:
    {
        int RetLimit[6] = {0};
        LimitDetection(RetLimit);
        if (RetLimit[3] == -1)
        {
            if ((DataArrayStart1[2]) < 0)
                DataArrayStart1[2] = 0;
        }
        else if (RetLimit[3] == 1)
        {
            if ((DataArrayStart1[2]) > 0)
                DataArrayStart1[2] = 0;
        }

        if (RetLimit[4] == -1)
        {
            if (DataArrayStart1[3] < 0)
                DataArrayStart1[3] = 0;
        }
        else if (RetLimit[4] == 1)
        {
            if (DataArrayStart1[3] > 0)
                DataArrayStart1[3] = 0;
        }

        if (RetLimit[5] == -1)
        {
            if (DataArrayStart1[1] < 0)
                DataArrayStart1[1] = 0;
        }
        else if (RetLimit[5] == 1)
        {
            if (DataArrayStart1[1] > 0)
                DataArrayStart1[1] = 0;
        }

        if (Master_motion == 1)
        {
            DataArrayStart1[4] = DataArrayStart1[2]; // 俯仰轴
            DataArrayStart1[5] = DataArrayStart1[3]; // 进给轴
            DataArrayStart1[6] = DataArrayStart1[1]; // 偏转轴
        }
        else if (feed_motion == 1)
        {
            DataArrayStart1[4] = 0;                   // 俯仰轴
            DataArrayStart1[5] = -DataArrayStart1[3]; // 进给轴
            DataArrayStart1[6] = 0;                   // 偏转轴
        }
        cAxis[4].SetUser60FF(DataArrayStart1[4]);
        cAxis[5].SetUser60FF(DataArrayStart1[5]);
        cAxis[6].SetUser60FF(DataArrayStart1[6]);
        SubState_SIL = eSubState_SM1_1;
        break;
    }
    }
    return;
}

void SILCallBack_RCM_1_1()
{
    SIL_count++;
    if (SIL_count % 50000 == 0)
    {
        cout << "XYZ缩放比为" << RCM_Scaling << endl;
        cout << "进入状态5" << RCM_Scaling << endl;
    }
    switch (SubState_SIL)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        if (Master_motion == 1)
        {
            X_Y_Z_stemp++;
            if (X_Y_Z_stemp == 1)
            {
                DataArrayStart1[1] = 1000 * (X_giTarPos - X_global) / RCM_Scaling / 30;
                //		   DataArrayStart1[2]= 4000*(Y_giTarPos- Y_global)/RCM_Scaling/30    ;
                DataArrayStart1[3] = 5000 * (Z_giTarPos - Z_global) / RCM_Scaling / 30;
            }
            else if (X_Y_Z_stemp <= 30)
            {
                DataArrayStart1[1] = DataArrayStart1[1];
                //	   DataArrayStart1[2]= DataArrayStart1[2]    ;
                DataArrayStart1[3] = DataArrayStart1[3];
            }
            else
            {
                DataArrayStart1[1] = 0;
                //	   DataArrayStart1[2]= 0   ;
                DataArrayStart1[3] = 0;
            }
        }
        else
        {
            DataArrayStart1[1] = 0;
            //	 DataArrayStart1[2]= 0       ;
            DataArrayStart1[3] = 0;
            X_Y_Z_stemp = 0;
        }
        SubState_SIL = eSubState_SM1_2;
        break;
    }
    case eSubState_SM1_2:
    {

        int RCM_11, RCM_33;
        RCM_11 = cAxis[4].GetActualPosition(); //
                                               //		 RCM_22= cAxis[5].GetActualPosition(); // 读取K时刻位置，Count信息
        RCM_33 = cAxis[6].GetActualPosition();

        // RE50每运动1mm需要2450个count
        for (int i = 1; i <= 3; i++)
        {
            if (DataArrayStart1[i] > 40)
            {
                DataArrayStart1[i] = 40;
            }
            else if (DataArrayStart1[i] < -40)
            {
                DataArrayStart1[i] = -40;
            }
            else
            {
                DataArrayStart1[i] = DataArrayStart1[i];
            }
        }

        if (abs(DataArrayStart1[1]) > 3 * abs(DataArrayStart1[3]))
        {
            DataArrayStart1[3] = 0;
        }
        else if (abs(DataArrayStart1[3]) > 3 * abs(DataArrayStart1[1]))
        {
            DataArrayStart1[1] = 0;
        }
        else
        {
        }

        /// 已经完成  俯仰和进给轴，偏转轴运动  OKOKOKOKOK
        DataArrayStart1[6] = -DataArrayStart1[1] / 2 + RCM_33;
        DataArrayStart1[4] = 1.5 * DataArrayStart1[3] + RCM_11;
        //		DataArrayStart1[5]=0+RCM_22;

        cAxis[4].SetUser607A(DataArrayStart1[4]); // 俯仰轴  俯仰轴 okOKOKOK限速40
        cAxis[6].SetUser607A(DataArrayStart1[6]); //  ok 偏转轴okokok 限速20
                                                  //		cAxis[5].SetUser607A(DataArrayStart1[5]) ;

        /// 已经完成  俯仰和进给轴，偏转轴运动  OKOKOKOKOK

        SubState_SIL = eSubState_SM1_1;
        break;
    }
    }
    return;
}

void RCM_power_on_velocity()
{
    switch (giSubState3) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        RCM_motor_power_off();
        giSubState3 = eSubState_SM1_3;
        break;
    }
    case eSubState_SM1_2:
    {
        usleep(100);
        int iCnt = 1;
        for (int i = 4; i < 7; i++)
        {
            if (!cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                cAxis[i].PowerOff();
            }
            if (cAxis[i].ReadStatus() & NC_AXIS_DISABLED_MASK)
            {
                iCnt++;
                cout << "cout" << iCnt << endl;
            }
        }
        if (iCnt == 4)
        {
            giSubState3 = eSubState_SM1_3;
        }
        break;
    }
    case eSubState_SM1_3:
    {
        sleep(1);
        int iCnt = 1;
        for (int i = 4; i < 7; i++)
        {
            cAxis[i].SetBoolParameter(0, MMC_UCUSER60FF_SRC, 0);
            cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_VELOCITY_MODE);
        }
        for (int i = 4; i < 7; i++)
        {
            if (cAxis[i].GetOpMode() != OPM402_CYCLIC_SYNC_VELOCITY_MODE)
            {
                cAxis[i].SetOpMode(OPM402_CYCLIC_SYNC_VELOCITY_MODE);
            }
            if (cAxis[i].GetOpMode() == OPM402_CYCLIC_SYNC_VELOCITY_MODE)
            {
                iCnt++;
            }
        }
        if (iCnt == 4)
        {
            giSubState3 = eSubState_SM1_4;
        }
        break;
    }
    case eSubState_SM1_4:
    {
        sleep(1);
        int iCnt = 1;
        for (int i = 4; i < 7; i++)
        {
            cAxis[i].SetUser60FF(0); // 将当前位置设置成成0
            cAxis[i].SetBoolParameter(2, MMC_UCUSER60FF_SRC, 0);
            cAxis[i].PowerOn();
            if (cAxis[i].ReadStatus() & NC_AXIS_STAND_STILL_MASK)
            {
                iCnt++;
            }
        }
        if (iCnt == 4)
        {
            cout << "111111111" << endl;
            giSubState3 = eSubState_SM1_5;
        }
        break;
    }
    case eSubState_SM1_5:
    {
        cout << "轴4-6的速度模式设置完毕" << endl;
        RCM_motor_on = 2;
        giSubState3 = eIDLE;
        giSubState2 = 2;
        break;
    }

    default:
    {
        break;
    }
    }
    return;
}

void sort_max_RCM(double x, double y, double z)
{
    double ttt, a1, b1, c1, cccc1, cccc2;
    int max_subscript, min_subscript, middle_subscript, max_velocity;
    max_velocity = 20000;
    int dd1 = 0;
    double ideal_scaling = 3;
    x = abs(x);
    y = abs(y);
    z = abs(z);

    max_subscript = 1;
    min_subscript = 3;
    if (x < y)
    {
        ttt = x;
        x = y;
        y = ttt;
        max_subscript = 2;
        min_subscript = 1;
        dd1 = 1;
    }
    if (x < z)
    {
        ttt = x;
        x = z;
        z = ttt;
        max_subscript = 3;
    }

    if (y < z)
    {
        ttt = y;
        y = z;
        z = ttt;
        min_subscript = 1;
        if (dd1 == 1)
        {
            min_subscript = 1;
        }
        else
        {
            min_subscript = 2;
        }
        dd1 = 2;
    }
    if (dd1 == 1)
    {
        min_subscript = 3;
    }
    middle_subscript = 6 - min_subscript - max_subscript;
    if (speed_T_0[max_subscript] > max_velocity)
    {
        a1 = max_velocity;
        cccc1 = speed_T_0[middle_subscript] / speed_T_0[max_subscript];
        cccc2 = speed_T_0[min_subscript] / speed_T_0[max_subscript];
        b1 = cccc1 * max_velocity;
        c1 = cccc2 * max_velocity;

        if (abs(speed_T_0[max_subscript]) > abs(ideal_scaling * speed_T_0[middle_subscript]))
        {
            b1 = 0;
            c1 = 0;
        }
        if (abs(speed_T_0[max_subscript]) > abs(ideal_scaling * speed_T_0[min_subscript]))
        {
            c1 = 0;
        }
    }
    else if (speed_T_0[max_subscript] < -max_velocity)
    {
        a1 = -max_velocity;
        cccc1 = speed_T_0[middle_subscript] / speed_T_0[max_subscript];
        cccc2 = speed_T_0[min_subscript] / speed_T_0[max_subscript];
        b1 = cccc1 * -max_velocity;
        c1 = cccc2 * -max_velocity;

        if (abs(speed_T_0[max_subscript]) > abs(ideal_scaling * speed_T_0[middle_subscript]))
        {
            b1 = 0;
            c1 = 0;
        }
        if (abs(speed_T_0[max_subscript]) > abs(ideal_scaling * speed_T_0[min_subscript]))
        {
            c1 = 0;
        }
    }
    else
    {
        a1 = speed_T_0[max_subscript];
        b1 = speed_T_0[middle_subscript];
        c1 = speed_T_0[min_subscript];
        if (abs(speed_T_0[max_subscript]) > abs(ideal_scaling * speed_T_0[middle_subscript]))
        {
            b1 = 0;
            c1 = 0;
        }
        if (abs(speed_T_0[max_subscript]) > abs(ideal_scaling * speed_T_0[min_subscript]))
        {
            c1 = 0;
        }
    }
    speed_T_0[max_subscript] = a1;
    speed_T_0[middle_subscript] = b1;
    speed_T_0[min_subscript] = c1;
}

void LimitDetection(int *RetLimit)
{
    int Limit[12] = {-260000, 260000, -260000, 260000, -260000, 260000,
                     -181878, 292222, -200000, 200000, -45000, 45000};
    //	int Limit[12]={-100000,100000, -100000,100000,  -100000,100000,
    //					   -50000,50000, -50000,50000,  -10000,10000 };
    // 以坐在试验台为基准
    // 1对应Z轴，正向向下；2对应X轴，正向向右；3对应Y轴，正向向前；
    // 4对应俯仰，正向向右；5对应进给，正向向下；6对应转台，正向转向自己
    for (int i = 0; i < MAX_AXES - 1; i++)
    {
        if (cAxis[i + 1].GetActualPosition() > Limit[2 * i + 1])
        {
            // cAxis[i+1].PowerOff();
            *(RetLimit + i) = 1;
        } // 超过正限位

        else if (cAxis[i + 1].GetActualPosition() < Limit[2 * i])
        {
            // cAxis[i+1].PowerOff();
            *(RetLimit + i) = -1;
        } // 超过负限位
        else // 正常
            *(RetLimit + i) = 0;
    }
}

int SILCallBackFun_3(void)
{
    SIL_count++;
    if (SIL_count % 5000 == 0)
    {
        cout << "XYZ缩放比为" << RCM_Scaling << endl;
    }
    switch (SubState_SIL)
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {

        if (giCommand_mode == 7)
        {
            X_Y_Z_stemp++;
            if (X_Y_Z_stemp == 1)
            {
                // 主手按键按下时，将全局变量中的数值清零；
                if (giTimeStamp == 1)
                {
                    for (int i = 1; i < 2; i++)
                    {
                        speed_T_04[i] = 0;
                        speed_T_03[i] = 0;
                        speed_T_02[i] = 0;
                        speed_T_01[i] = 0;
                    }
                }
                // 计算T0时刻速度；
                for (int i = 1; i < 2; i++)
                {
                    speed_T_04[i] = speed_T_03[i];
                    speed_T_03[i] = speed_T_02[i];
                    speed_T_02[i] = speed_T_01[i];
                    speed_T_01[i] = speed_T_1[i];
                }
                // XYZ与主手坐标系相对性，对应较好
                speed_T_0[1] = X_Y_Z_resoluion * (Y_giTarPos - Y_global) / RCM_Scaling / 30 * 1000;
                //					   speed_T_0[2]= X_Y_Z_resoluion*(Y_giTarPos- Y_global)/RCM_Scaling/30*1000	 ;
                //					   speed_T_0[3]= X_Y_Z_resoluion*(Z_giTarPos- Z_global)/RCM_Scaling/30*1000  ;
                // 计算
                for (int i = 1; i < 2; i++)
                {
                    speed_T_1[i] = (speed_T_0[i] + speed_T_01[i] + speed_T_02[i] + speed_T_03[i] + speed_T_04[i]) / 5;
                }

                //	   sort_max_X_Y_Z(speed_T_1[1],speed_T_1[2],speed_T_1[3]);//意图识别算法
                if (speed_T_1[1] > 30000)
                {
                    speed_T_1[1] = 30000;
                }
                else if (speed_T_1[1] < -30000)
                {
                    speed_T_1[1] = -30000;
                }

                // 计算第1ms时的速度，注意此处有递增量
                for (int i = 1; i < 2; i++)
                {
                    DataArrayStart1[i] = speed_T_01[i] + (speed_T_1[i] - speed_T_01[i]) / 10 * X_Y_Z_stemp;
                }
            }
            else if (X_Y_Z_stemp <= 10)
            {
                for (int i = 1; i < 2; i++)
                {
                    DataArrayStart1[i] = speed_T_01[i] + (speed_T_1[i] - speed_T_01[i]) / 10 * X_Y_Z_stemp;
                }
            }
            else
            {
            }
        }
        else
        {
            for (int i = 1; i < 2; i++)
            {
                DataArrayStart1[i] = 0;
            }
            X_Y_Z_stemp = 0;
        }
        SubState_SIL = eSubState_SM1_2;
    }
    case eSubState_SM1_2:
    {

        int RetLimit[6] = {0};
        LimitDetection(RetLimit);
        if (RetLimit[0] == -1)
        {
            if ((-DataArrayStart1[2]) < 0)
                DataArrayStart1[2] = 0;
        }
        else if (RetLimit[0] == 1)
        {
            if ((-DataArrayStart1[2]) > 0)
                DataArrayStart1[2] = 0;
        }

        if (RetLimit[1] == -1)
        {
            if (DataArrayStart1[1] < 0)
                DataArrayStart1[1] = 0;
        }
        else if (RetLimit[1] == 1)
        {
            if (DataArrayStart1[1] > 0)
                DataArrayStart1[1] = 0;
        }

        if (RetLimit[2] == -1)
        {
            if (DataArrayStart1[3] < 0)
                DataArrayStart1[3] = 0;
        }
        else if (RetLimit[2] == 1)
        {
            if (DataArrayStart1[3] > 0)
                DataArrayStart1[3] = 0;
        }

        DataArrayStart1[5] = DataArrayStart1[1]; /// OK

        cAxis[5].SetUser60FF(DataArrayStart1[5]); /// OK

        SubState_SIL = eSubState_SM1_1;
        break;
    }
    }
    return 0;
}

void RCM_scaling_feed()
{
    switch (giSubState2) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        if (RCM_motor_on == 2)
        {
            giSubState2 = 2;
            // X_Y_Z_power_on_velocity(); //使用目标速度模式
        }
        else
        {
            giSubState2 = eSubState_SM1_4;
        }
        Exit_flag = 3;
        RCM_Scaling = 2;
        break;
    }
    case eSubState_SM1_4:
    {
        RCM_power_on_velocity(); // 使用目标速度模式
        break;
    }
    case eSubState_SM1_2:
    {
        usleep(100);
        giSubState2 = 3;
        break;
    }
    case eSubState_SM1_3:
    {
        SIL_flag = 7;
        TS_FLAG = 1;
        giSubState2 = eIDLE;
        break;
    }
    default:
    {
        break;
    }
    }
    return;
}

void RCM_scaling_mov0()
{
    switch (giSubState2) //
    {
    case eIDLE:
    {
        break;
    }
    case eSubState_SM1_1:
    {
        if (RCM_motor_on == 2)
        {
            giSubState2 = 2;
            // X_Y_Z_power_on_velocity(); //使用目标速度模式
        }
        else
        {
            giSubState2 = eSubState_SM1_4;
        }
        Exit_flag = 3;
        RCM_Scaling = 2;
        break;
    }
    case eSubState_SM1_4:
    {
        RCM_power_on_velocity(); // 使用目标速度模式
        break;
    }
    case eSubState_SM1_2:
    {
        usleep(100);
        giSubState2 = 3;
        break;
    }
    case eSubState_SM1_3:
    {
        SIL_flag = 8;
        TS_FLAG = 1;
        giSubState2 = eIDLE;
        break;
    }
    default:
    {
        break;
    }
    }
    return;
}

int SILCallBackFun_8(void)
{

    int a05_position;
    a05_position = cAxis[5].GetActualPosition();

    if (a05_position <= -2000)
    {
        cAxis[5].SetUser60FF(5000); /// OK
    }
    else if (a05_position >= 2000)
    {
        cAxis[5].SetUser60FF(-5000); /// OK
    }
    else
    {
        cAxis[5].SetUser60FF(0); /// OK
    }
    return 0;
}

void Robot_1_angle_to_count(double Axis_X, double Axis_Y, double Axis_Z, double Axis_XUANZHUAN, double Axis_FUYANG, double Axis_JINJI, double r[6])
{
    // 输入机器人的各关节位置，输出各轴的位置count  关节与轴需要匹配

    double angle_axis_07, angle_axis_08, angle_axis_09, angle_axis_10, angle_axis_11, angle_axis_12;
    double A_2, A_3, A_4, A_5;
    angle_axis_07 = Axis_Z; // 注意机器人X,Y,Z对应关系
    angle_axis_08 = Axis_Y;
    angle_axis_09 = Axis_X;
    angle_axis_10 = Axis_FUYANG;
    angle_axis_11 = Axis_JINJI;
    angle_axis_12 = Axis_XUANZHUAN;

    A_2 = angle_axis_10 * angle_axis_10;
    A_3 = A_2 * angle_axis_10;
    A_4 = A_3 * angle_axis_10;
    A_5 = A_4 * angle_axis_10;

    *r = angle_axis_07 * 2000;
    *(r + 1) = angle_axis_08 * 2000;
    *(r + 2) = angle_axis_09 * 2000;

    *(r + 3) = -(185.468028012459 / sin(angle_axis_10) * sin(PII - asin(80.0975496422181 / 185.468028012459 * sin(angle_axis_10)) - angle_axis_10) - 234.961275547133) * 5000 - 180000;

    *(r + 4) = angle_axis_11 * 4000;
    *(r + 5) = angle_axis_12 / PII * 180 * 1000;
}

void Robot_1_count_to_angle(double Axis_Z, double Axis_Y, double Axis_X, double Axis_FUYANG, double Axis_JINJI, double Axis_XUANZHUAN, double r[6])
{
    // 输入各轴的位置count，机器人的各关节位置    关节与轴需要匹配

    double count_axis_07, count_axis_08, count_axis_09, count_axis_10, count_axis_11, count_axis_12, d_count_robot_1;
    count_axis_07 = Axis_Z; // 注意机器人X,Y,Z对应关系
    count_axis_08 = Axis_Y;
    count_axis_09 = Axis_X;
    count_axis_10 = Axis_FUYANG;
    count_axis_11 = Axis_JINJI;
    count_axis_12 = Axis_XUANZHUAN;

    *r = count_axis_09 / 2000;
    *(r + 1) = count_axis_08 / 2000;
    *(r + 2) = count_axis_07 / 2000;

    d_count_robot_1 = -(count_axis_10 + 180000) / 5000;

    *(r + 3) = count_axis_12 * PII / 180 / 1000;
    *(r + 4) = acos((80.0975496422181 * 80.0975496422181 + (234.961275547133 + d_count_robot_1) * (234.961275547133 + d_count_robot_1) - 185.468028012459 * 185.468028012459) / (2 * 80.0975496422181 * (234.961275547133 + d_count_robot_1))) ;
    *(r + 5) = count_axis_11 / 4000;
}

void Robot_1_forward_solution(double Axis_X, double Axis_Y, double Axis_Z, double Axis_XUANZHUAN, double Axis_FUYANG, double Axis_JINJI, double D6_X, double D6_Y, double r[3])
{
    // 初始输入进给轴-d7_offset，找RCM点
    double D1, D2, D3, SETA4, SETA5, D6_Z;

    D1 = Axis_X; // 在角度和count值转换函数里已对对应
    D2 = Axis_Y;
    D3 = Axis_Z;

    SETA4 = Axis_XUANZHUAN - 1.55207344434630;     // seta5_offset
    SETA5 = Axis_FUYANG + 0.243672398490810; // seta6_offset
    D6_Z = Axis_JINJI + 0 * -24.1906477055518;

//    *r = 0.58767228628179772752068856529074 * sin(SETA4) - 0.077221834835561512119773522825306 * cos(SETA4) - 0.99999773671282712131897933311212 * D3 + 2.387214043285693865215080222697 * sin(SETA5) * (0.0000075668312440046156205353990246659 * sin(SETA4) - 0.0092151925873939853057530785384238 * cos(SETA4) + 0.24338055690938470353591043653795) - 2.387214043285693865215080222697 * cos(SETA5) * (0.00079643261448727505802563530639827 * cos(SETA4) + 0.96992779258782051001440300296761 * sin(SETA4)) + D6_Z * (0.013724828387492411899361102505112 * cos(SETA4) - 0.000011269808989466638765132875110605 * sin(SETA4) + 0.9998998695910097378458658567979 * sin(SETA5) * (0.00079643261448727505802563530639827 * cos(SETA4) + 0.96992779258782051001440300296761 * sin(SETA4)) + 0.9998998695910097378458658567979 * cos(SETA5) * (0.0000075668312440046156205353990246659 * sin(SETA4) - 0.0092151925873939853057530785384238 * cos(SETA4) + 0.24338055690938470353591043653795) + 0.000032723339324672872039508268880194) - 0.00018526609276980611769023739363194;
//    *(r + 1) = 2.387214043285693865215080222697 * cos(SETA5) * (0.99997166946732767581352460899006 * cos(SETA4) - 0.0025942594970567829564874195879427 * sin(SETA4)) - 0.00078164162431447594037053991976511 * D3 - 0.60601770945970619868469338588957 * cos(SETA4) - 0.078539583607071716569002464220081 * sin(SETA4) - 0.99998881679137574529647736198967 * D2 - 2.387214043285693865215080222697 * sin(SETA5) * (0.000024647815094843290664311712896051 * cos(SETA4) + 0.0095006366314067195124368753808029 * sin(SETA4) + 0.0070658030922520188358601630981392) - 1.0 * D6_Z * (0.9998998695910097378458658567979 * sin(SETA5) * (0.99997166946732767581352460899006 * cos(SETA4) - 0.0025942594970567829564874195879427 * sin(SETA4)) - 0.014149960090509213129155620223453 * sin(SETA4) - 0.000036709708353369878931894508171771 * cos(SETA4) + 0.9998998695910097378458658567979 * cos(SETA5) * (0.000024647815094843290664311712896051 * cos(SETA4) + 0.0095006366314067195124368753808029 * sin(SETA4) + 0.0070658030922520188358601630981392) + 0.00000095002113202975419089605080727305) + 0.0000053786290400746002100616613954939;
//    *(r + 2) = D1 + 0.0047293014478318028820380547472269 * D2 - 0.0019787889211306630035291561494103 * D3 + 0.014963306303284101701069886809862 * cos(SETA4) - 0.14804524387104800306639783960532 * sin(SETA4) + 2.387214043285693865215080222697 * cos(SETA5) * (0.0074850489521597890011645381091985 * cos(SETA4) + 0.24337901919306812616008822415428 * sin(SETA4)) + 2.387214043285693865215080222697 * sin(SETA5) * (0.002312321134350947731948105793821 * cos(SETA4) - 0.000071114744981367952057318824199082 * sin(SETA4) + 0.96985860399038248825151646091777) + D6_Z * (0.00010591614460936420107386873855428 * sin(SETA4) - 0.0034439009759983105510414633826982 * cos(SETA4) - 0.9998998695910097378458658567979 * sin(SETA5) * (0.0074850489521597890011645381091985 * cos(SETA4) + 0.24337901919306812616008822415428 * sin(SETA4)) + 0.9998998695910097378458658567979 * cos(SETA5) * (0.002312321134350947731948105793821 * cos(SETA4) - 0.000071114744981367952057318824199082 * sin(SETA4) + 0.96985860399038248825151646091777) + 0.00013040077070391092016846736403776) - 0.00073827554831085341592130693763696;

    *r = 0.58767228628179772752068856529074*sin(SETA4) - 0.077221834835561512119773522825306*cos(SETA4) - 0.99999773671282712131897933311212*D3 + 2.387214043285693865215080222697*sin(SETA5)*(0.0000075668312440046156205353990246659*sin(SETA4) - 0.0092151925873939853057530785384238*cos(SETA4) + 0.24338055690938470353591043653795) - 2.387214043285693865215080222697*cos(SETA5)*(0.00079643261448727505802563530639827*cos(SETA4) + 0.96992779258782051001440300296761*sin(SETA4)) - D6_X*(1.0*sin(SETA5)*(0.0000075668312440046156205353990246659*sin(SETA4) - 0.0092151925873939853057530785384238*cos(SETA4) + 0.24338055690938470353591043653795) - cos(SETA5)*(0.00079643261448727505802563530639827*cos(SETA4) + 0.96992779258782051001440300296761*sin(SETA4))) + D6_Z*(0.013724828387492411899361102505112*cos(SETA4) - 0.000011269808989466638765132875110605*sin(SETA4) + 0.9998998695910097378458658567979*sin(SETA5)*(0.00079643261448727505802563530639827*cos(SETA4) + 0.96992779258782051001440300296761*sin(SETA4)) + 0.9998998695910097378458658567979*cos(SETA5)*(0.0000075668312440046156205353990246659*sin(SETA4) - 0.0092151925873939853057530785384238*cos(SETA4) + 0.24338055690938470353591043653795) + 0.000032723339324672872039508268880194) - 1.0*D6_Y*(0.00079631692427657358340164904845667*sin(SETA4) - 0.96978690037842506721007717257295*cos(SETA4) + 0.014150999677823610650717611747496*sin(SETA5)*(0.00079643261448727505802563530639827*cos(SETA4) + 0.96992779258782051001440300296761*sin(SETA4)) + 0.014150999677823610650717611747496*cos(SETA5)*(0.0000075668312440046156205353990246659*sin(SETA4) - 0.0092151925873939853057530785384238*cos(SETA4) + 0.24338055690938470353591043653795) - 0.0023122085695895536561872410744315) - 0.00018526609276980611769023739363194;
    *(r + 1) = 2.387214043285693865215080222697*cos(SETA5)*(0.99997166946732767581352460899006*cos(SETA4) - 0.0025942594970567829564874195879427*sin(SETA4)) - 0.00078164162431447594037053991976511*D3 - 0.60601770945970619868469338588957*cos(SETA4) - 0.078539583607071716569002464220081*sin(SETA4) - 0.99998881679137574529647736198967*D2 + D6_Y*(0.0025938826535895901697477266436926*cos(SETA4) + 0.99982641306894341695664296659364*sin(SETA4) + 0.014150999677823610650717611747496*sin(SETA5)*(0.99997166946732767581352460899006*cos(SETA4) - 0.0025942594970567829564874195879427*sin(SETA4)) + 0.014150999677823610650717611747496*cos(SETA5)*(0.000024647815094843290664311712896051*cos(SETA4) + 0.0095006366314067195124368753808029*sin(SETA4) + 0.0070658030922520188358601630981392) - 0.000067127837442743194961251368902017) - D6_X*(1.0*cos(SETA5)*(0.99997166946732767581352460899006*cos(SETA4) - 0.0025942594970567829564874195879427*sin(SETA4)) - sin(SETA5)*(0.000024647815094843290664311712896051*cos(SETA4) + 0.0095006366314067195124368753808029*sin(SETA4) + 0.0070658030922520188358601630981392)) - 2.387214043285693865215080222697*sin(SETA5)*(0.000024647815094843290664311712896051*cos(SETA4) + 0.0095006366314067195124368753808029*sin(SETA4) + 0.0070658030922520188358601630981392) - 1.0*D6_Z*(0.9998998695910097378458658567979*sin(SETA5)*(0.99997166946732767581352460899006*cos(SETA4) - 0.0025942594970567829564874195879427*sin(SETA4)) - 0.014149960090509213129155620223453*sin(SETA4) - 0.000036709708353369878931894508171771*cos(SETA4) + 0.9998998695910097378458658567979*cos(SETA5)*(0.000024647815094843290664311712896051*cos(SETA4) + 0.0095006366314067195124368753808029*sin(SETA4) + 0.0070658030922520188358601630981392) + 0.00000095002113202975419089605080727305) + 0.0000053786290400746002100616613954939;
    *(r + 2) = D1 + 0.0047293014478318028820380547472269*D2 - 0.0019787889211306630035291561494103*D3 + 0.014963306303284101701069886809862*cos(SETA4) - 0.14804524387104800306639783960532*sin(SETA4) - 1.0*D6_X*(cos(SETA5)*(0.0074850489521597890011645381091985*cos(SETA4) + 0.24337901919306812616008822415428*sin(SETA4)) + sin(SETA5)*(0.002312321134350947731948105793821*cos(SETA4) - 0.000071114744981367952057318824199082*sin(SETA4) + 0.96985860399038248825151646091777)) + 2.387214043285693865215080222697*cos(SETA5)*(0.0074850489521597890011645381091985*cos(SETA4) + 0.24337901919306812616008822415428*sin(SETA4)) + 2.387214043285693865215080222697*sin(SETA5)*(0.002312321134350947731948105793821*cos(SETA4) - 0.000071114744981367952057318824199082*sin(SETA4) + 0.96985860399038248825151646091777) + D6_Z*(0.00010591614460936420107386873855428*sin(SETA4) - 0.0034439009759983105510414633826982*cos(SETA4) - 0.9998998695910097378458658567979*sin(SETA5)*(0.0074850489521597890011645381091985*cos(SETA4) + 0.24337901919306812616008822415428*sin(SETA4)) + 0.9998998695910097378458658567979*cos(SETA5)*(0.002312321134350947731948105793821*cos(SETA4) - 0.000071114744981367952057318824199082*sin(SETA4) + 0.96985860399038248825151646091777) + 0.00013040077070391092016846736403776) + D6_Y*(0.0074839616701039885936544746626487*sin(SETA4) - 0.24334366583171828887576120938499*cos(SETA4) + 0.014150999677823610650717611747496*sin(SETA5)*(0.0074850489521597890011645381091985*cos(SETA4) + 0.24337901919306812616008822415428*sin(SETA4)) - 0.014150999677823610650717611747496*cos(SETA5)*(0.002312321134350947731948105793821*cos(SETA4) - 0.000071114744981367952057318824199082*sin(SETA4) + 0.96985860399038248825151646091777) + 0.0092140284495760094282172562771757) - 0.00073827554831085341592130693763696;
}
void Robot_1_inverse_solution(double RCM_X, double RCM_Y, double RCM_Z, double End_position_X, double End_position_Y, double End_position_Z, double r[6])
//double r[6]实际上退化成了指针，也就是在函数内部，能够修改指针指向的数组的值，而前面double的是数值，在传入函数时相当于生成了内部副本，无法改变外部的值
{

    double alfa5, alfa6, P_RCM_END_X, P_RCM_END_Y, P_RCM_END_Z, DD6;
    double SETA55, SETA55_seta5_only, SETA44_E, SETA4_only;
    double Base_end_position_1[3];
    // RCM坐标系下末端点位置
    alfa5 = -1.561295278055250;
    alfa6 = 1.556644854783027;
    P_RCM_END_X = 0.0007964326144872729 * (End_position_X - RCM_X) - 0.999971669467327 * (End_position_Y - RCM_Y) - 0.007485048952160 * (End_position_Z - RCM_Z);
    P_RCM_END_Y = 0.969927792587820 * (End_position_X - RCM_X) + 0.002594259497057 * (End_position_Y - RCM_Y) - 0.243379019193068 * (End_position_Z - RCM_Z);
    P_RCM_END_Z = 0.243391542295143 * (End_position_X - RCM_X) - 0.007066122019013 * (End_position_Y - RCM_Y) + 0.969902380169676 * (End_position_Z - RCM_Z);
    DD6 = sqrt(P_RCM_END_X * P_RCM_END_X + P_RCM_END_Y * P_RCM_END_Y + P_RCM_END_Z * P_RCM_END_Z);
    // 第五关节
    SETA55 = acos(-(P_RCM_END_Z / DD6 - cos(alfa5) * cos(alfa6)) / (sin(alfa5) * sin(alfa6)));
    SETA55_seta5_only = SETA55 - 0.243672398490810; // seta6_offset
    // 第四关节
    SETA44_E = -acos(((sin(alfa6) * sin(SETA55)) / (1 - (P_RCM_END_Z / DD6) * (P_RCM_END_Z / DD6)) * P_RCM_END_X / DD6 - (cos(alfa6) * sin(alfa5) + cos(alfa5) * sin(alfa6) * cos(SETA55)) / (1 - (P_RCM_END_Z / DD6) * (P_RCM_END_Z / DD6)) * P_RCM_END_Y / DD6));
    SETA4_only = SETA44_E + 1.552073444346298; // seta5_offset
    // 机器人1基坐标下末端点位置

    Robot_1_forward_solution(0, 0, 0, SETA4_only, SETA55_seta5_only, 0, 0, 0, Base_end_position_1);

    ////这没看明白
    *r = -0.001982490068281 * (RCM_X - *Base_end_position_1) + 0.004729354337188 * (RCM_Y - *(Base_end_position_1 + 1)) + RCM_Z - *(Base_end_position_1 + 2);
    *(r + 1) = 0.0007816521347768367 * (RCM_X - *Base_end_position_1) - 1.000011183333690 * (RCM_Y - *(Base_end_position_1 + 1));
    *(r + 2) = -1.000002263292295 * (RCM_X - *Base_end_position_1);
    *(r + 3) = SETA4_only;
    *(r + 4) = SETA55_seta5_only;
    *(r + 5) = DD6;
}
// 模糊规则前件参数
const int8_t FuzzyController::RULE_ANTECEDENTS[8] = {1, 2, 3, 3, 0, 0, 1, 2};

// 模糊规则后件参数
const int8_t FuzzyController::RULE_CONSEQUENTS[8] = {1, 3, 5, 2, 3, 1, 2, 4};

// 三角形隶属函数参数
const double FuzzyController::TRIANGLE_PARAMS[6] = {
    0.3, 0.5, 0.7, // 第一组参数
    0.5, 0.7, 0.9  // 第二组参数
};

// 核心隶属度计算函数
double FuzzyController::evaluateCommonMembershipFcn(double x)
{
    double y = 0.0;
    if ((x > 0.0) && (x < 0.5))
        y = x * 2.0;
    if ((x > 0.5) && (x < 1.0))
        y = (1.0 - x) * 2.0;
    if (x == 0.5)
        y = 1.0;
    return y;
}

// 三角形隶属度生成器
void FuzzyController::trimf(const double x[101], const double params[3], double y[101])
{
    double a = params[0];
    double b = params[1];
    double c = params[2];

    for (int i = 0; i < 101; i++)
    {
        y[i] = 0.0;
        double x_val = x[i];

        if (a != b && (a < x_val) && (x_val < b))
            y[i] = (x_val - a) / (b - a);

        if (b != c && (b < x_val) && (x_val < c))
            y[i] = (c - x_val) / (c - b);

        if (x_val == b)
            y[i] = 1.0;
    }
}

// 模糊控制器主函数
void FuzzyController::calculateGains(double *K_f, double *K_i,
                                     double lamuda_0, double sigma_0)
{
    // 模糊化输入变量
    double inputMFCache[6];
    inputMFCache[0] = std::exp(-(lamuda_0 * lamuda_0) / EXPONENTIAL_SIGMA);
    inputMFCache[1] = std::exp(-((lamuda_0 - 1.0) * (lamuda_0 - 1.0)) / EXPONENTIAL_SIGMA);
    inputMFCache[2] = evaluateCommonMembershipFcn(lamuda_0);
    inputMFCache[3] = std::exp(-(sigma_0 * sigma_0) / EXPONENTIAL_SIGMA);
    inputMFCache[4] = std::exp(-((sigma_0 - 1.0) * (sigma_0 - 1.0)) / EXPONENTIAL_SIGMA);
    inputMFCache[5] = evaluateCommonMembershipFcn(sigma_0);

    // 规则前件激活强度
    double ruleActivations[4] = {0};
    double sumActivations = 0.0;

    for (int rule = 0; rule < 4; rule++)
    {
        double activation = inputMFCache[RULE_ANTECEDENTS[rule] - 1];

        if (RULE_ANTECEDENTS[rule + 4] != 0)
            activation *= inputMFCache[RULE_ANTECEDENTS[rule + 4] + 2];

        ruleActivations[rule] = activation;
        sumActivations += activation;
    }

    // 规则后件评估
    double outputMFCache[1010] = {0};    // 101点×10个隶属函数
    double aggregatedOutputs[202] = {0}; // 101点×2个输出
    // 输出采样点 (0.00, 0.00) 到 (1.00, 1.00) 按0.01步进
    for (int i = 0; i < 101; i++)
    {
        OUTPUT_SAMPLE_POINTS[2 * i] = i * 0.01;
        OUTPUT_SAMPLE_POINTS[2 * i + 1] = i * 0.01;
    }
    // 生成输出隶属度函数
    for (int i = 0; i < 101; i++)
    {
        // 输出1
        double out1 = OUTPUT_SAMPLE_POINTS[i * 2];
        double out2 = OUTPUT_SAMPLE_POINTS[i * 2 + 1];

        // 高斯隶属函数
        outputMFCache[10 * i] = std::exp(-(out1 * out1) / GAUSSIAN_SIGMA);
        outputMFCache[10 * i + 2] = std::exp(-((out1 - 1.0) * (out1 - 1.0)) / GAUSSIAN_SIGMA);
        outputMFCache[10 * i + 5] = std::exp(-(out2 * out2) / GAUSSIAN_SIGMA);
        outputMFCache[10 * i + 9] = std::exp(-((out2 - 1.0) * (out2 - 1.0)) / GAUSSIAN_SIGMA);

        // 三角形隶属函数
        double x1[101], x2[101], y[101];
        for (int j = 0; j <= 100; j++)
        {
            x1[j] = OUTPUT_SAMPLE_POINTS[j * 2];
            x2[j] = OUTPUT_SAMPLE_POINTS[j * 2 + 1];
        }

        trimf(x1, &TRIANGLE_PARAMS[0], y);
        for (int j = 0; j < 101; j++)
            outputMFCache[10 * j + 3] = y[j];

        trimf(x1, &TRIANGLE_PARAMS[3], y);
        for (int j = 0; j < 101; j++)
            outputMFCache[10 * j + 4] = y[j];

        trimf(x2, &TRIANGLE_PARAMS[0], y);
        for (int j = 0; j < 101; j++)
            outputMFCache[10 * j + 6] = y[j];

        trimf(x2, &TRIANGLE_PARAMS[3], y);
        for (int j = 0; j < 101; j++)
            outputMFCache[10 * j + 7] = y[j];
    }

    // 规则聚合
    for (int output = 0; output < 2; output++)
    {
        for (int rule = 0; rule < 4; rule++)
        {
            for (int point = 0; point < 101; point++)
            {
                int cacheIdx = (RULE_CONSEQUENTS[output * 4 + rule] - 1) +
                               (output * 5) + (10 * point);
                double activation = outputMFCache[cacheIdx] * ruleActivations[rule];

                if (aggregatedOutputs[output * 101 + point] < activation)
                {
                    aggregatedOutputs[output * 101 + point] = activation;
                }
            }
        }
    }

    // 去模糊化
    double defuzzified[2] = {0.5, 0.5}; // 默认值

    if (sumActivations != 0.0)
    {
        for (int output = 0; output < 2; output++)
        {
            double sumWeights = 0.0;
            double weightedSum = 0.0;

            for (int i = 0; i < 101; i++)
            {
                sumWeights += aggregatedOutputs[output * 101 + i];
            }

            if (sumWeights != 0.0)
            {
                for (int i = 0; i < 101; i++)
                {
                    double sample = OUTPUT_SAMPLE_POINTS[2 * i + output];
                    weightedSum += sample * aggregatedOutputs[output * 101 + i];
                }
                defuzzified[output] = weightedSum / sumWeights;
            }
        }
    }

    // 输出计算
    *K_f = defuzzified[0];
    *K_i = defuzzified[1];
}

double coefficient(double x, double low, double high, double k)
{
    double center = (low + high) / 2.0;
    double result = 1 / (1 + exp(-k * (x - center)));
    return result;
}

double sign(double x)
{
    if (x > 0)
        return 1.0;
    if (x < 0)
        return -1.0;
    return 0.0;
}

double u_caculate(double e, double e_dot, double M, double B, double k_i,
                  double alpha, double beta, double e_l, double sita)
{
    double z = e_dot + alpha * e + e_l;
    double sign_z = sign(z);
    double u = 1 / M * (B * e_dot + k_i * e) - alpha * e_dot + beta * e_l - sita * sign_z;
    return u;
}

void alpha_beta(double M, double B, double k_i, double output[2])
{
    double alpha = (B + sqrt(B * B - 4 * M * k_i)) / 2 / M;
    double beta = (B - sqrt(B * B - 4 * M * k_i)) / 2 / M;
    *output = alpha;
    *(output + 1) = beta;
}

double e_l_caculate(double delta_F, double k_f, double M, double beta, double dt, double e_l_last)
{
    double K = k_f / M;
    double e_l = 1 / (1 + beta * dt) * (e_l_last + K * dt * delta_F);
    return e_l;
}

double admittance_control(double delta_F, double Xc, double Xc_dot, double u,
                          double k_f, double M, double B, double k_i)
{
    double Xc_dotdot = 1 / M * (k_f * delta_F - B * Xc_dot - k_i * Xc) + u;
    double velocity_theory = Xc_dot + Xc_dotdot * system_T;
    // 速度保护
    if (velocity_theory > 12)
    {
        velocity_theory = 12;
    }
    else if (velocity_theory < -12)
    {
        velocity_theory = -12;
    }
    if (abs(velocity_theory) < 0.01)
    {
        velocity_theory = 0;
    }

    return velocity_theory;
}

// virtual fixture
double virtual_fixture(double eyeball_x, double eyeball_y, double eyeball_z,
                       double x, double y, double z, double R)
{
    double distance = sqrt((eyeball_x - x) * (eyeball_x - x) +
                           (eyeball_y - y) * (eyeball_y - y) +
                           (eyeball_z - z) * (eyeball_z - z));
    double nnn = (R - distance) / distance;
    if (nnn < 0)
        nnn = 0;
    return nnn;
}

// Threshold
void Threshold_caculate(double Fe, double F_0, double t, double delta_t,
                        double alpha, double K_f, double gama, double output[2])
{
    double Fd_last = F_0 / 2.0 * (exp(-(t - delta_t)) + 1);
    double Fd = F_0 / 2.0 * (exp(-t) + 1);
    double delta_Fe = Fe - Fd;
    double Fd_dot = Fd - Fd_last;
    if (t < delta_t)
    {
        Fd_dot = 0;

    }
    double x_dot = alpha * Fd_dot - K_f * delta_Fe;
    double delta_alpha = -gama * Fd_dot * delta_Fe;
    alpha += delta_alpha;
    *output = x_dot;
    *(output + 1) = alpha;
}
