int  giCommand_mode;//模式选择指令 ,总状态指令
int  giCommand_execute=0;//执行指令
int  giAxis;    //选择将要移动的电机轴
int  Master_motion;  //主手按键命令，1代表可以运动,0代表不能运动
int  feed_motion;



/////函数区域
void  MMC_MbusReadHoldingRegisterTable_wrapper(
		MMC_MODBUSREADHOLDINGREGISTERSTABLE_IN *mbus_read_in,
		MMC_MODBUSREADHOLDINGREGISTERSTABLE_OUT *mbus_read_out);
void MMC_MbusWriteHoldingRegisterTable_wrapper(
		MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_IN *mbus_write_in,
		MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_OUT *mbus_write_out);


#define 	MODBUS_READ_OUTPUTS_INDEX	0
#define 	MODBUS_READ_CNT				46	// 需要读取寄存器的数量


///////寄存器 ，变量区
int  giCommand; //来自主机的命令
int singal_motion;

/////预定义区域
#define		Motion_emer		18
#define		a1_Motion_0		2
#define		a1_Motion_1		3
#define		a2_Motion_0		4
#define		a2_Motion_1		5
#define		a3_Motion_0		6
#define		a3_Motion_1		7
#define		a4_Motion_0		8
#define		a4_Motion_1		9
#define		a5_Motion_0		10
#define		a5_Motion_1		11
#define		a6_Motion_0		12
#define		a6_Motion_1		13
#define		giInit_motor    14

double system_T = 0.02;

double FBG_force_x_1;
double FBG_force_y_1;
double FBG_force_x_1_last=0;
double FBG_force_y_1_last=0;
double FBG_force_x_2;
double FBG_force_y_2;
double FBG_force_x_2_last=0;
double FBG_force_y_2_last=0;

double force_flag_1_x=0;
double force_flag_1_y=0;
double force_flag_2_x=0;
double force_flag_2_y=0;

//double FBG_robot_1_x;
//double FBG_robot_1_y;
//double FBG_robot_2_x;
//double FBG_robot_2_y;

double Force_x_04=0;
double Force_x_03=0;
double Force_x_02=0;
double Force_x_01=0;

double Force_x_08=0;
double Force_x_07=0;
double Force_x_06=0;
double Force_x_05=0;

double Force_y_04=0;
double Force_y_03=0;
double Force_y_02=0;
double Force_y_01=0;

double Force_y_08=0;
double Force_y_07=0;
double Force_y_06=0;
double Force_y_05=0;

double position_A1;
double position_A2;
double position_A3;
double position_A4;
double position_A5;
double position_A6;

double system_count;


double base_position_robot_1[3];
double delta_position_x_robot_1=0;
double delta_position_y_robot_1=0;
double delta_position_z_robot_1=0;

double base_position_robot_2[3];
double delta_position_x_robot_2=0;
double delta_position_y_robot_2=0;
double delta_position_z_robot_2=0;

double *All_robot_1_position;
double position_robot_1_x=0;
double position_robot_1_y=0;
double position_robot_1_z=0;

double *All_robot_2_position;
double position_robot_2_x=0;
double position_robot_2_y=0;
double position_robot_2_z=0;


double desired_position_x_last_robot_1=0;
double desired_position_y_last_robot_1=0;
double desired_position_z_last_robot_1=0;

double desired_position_last_robot_1[3];
double desired_position_last_robot_2[3];

double angle_robot_1[6];
double angle_robot_2[6];
double angle_inverse_robot_1[6];
double angle_inverse_robot_2[6];
double count_robot_1[6];
double count_robot_2[6];
double angle_robot_1_last[6];
double angle_robot_2_last[6];
double angle_middle_robot_1[6];
double angle_middle_robot_2[6];

double count_robot_1_01=0;
double count_robot_1_02=0;
double count_robot_1_03=0;
double count_robot_1_04=0;
double count_robot_1_05=0;
double count_robot_1_06=0;
int count_robot_2_01=0;
int count_robot_2_02=0;
int count_robot_2_03=0;
int count_robot_2_04=0;
int count_robot_2_05=0;
int count_robot_2_06=0;

double Velocity_robot_1_01=0;
double Velocity_robot_1_02=0;
double Velocity_robot_1_03=0;
double Velocity_robot_1_04=0;
double Velocity_robot_1_05=0;
double Velocity_robot_1_06=0;
double Velocity_robot_2_01=0;
double Velocity_robot_2_02=0;
double Velocity_robot_2_03=0;
double Velocity_robot_2_04=0;
double Velocity_robot_2_05=0;
double Velocity_robot_2_06=0;

double velocity_01;
double velocity_02;
double velocity_03;
double velocity_04;


int SubState_SIL_attimadance=0;
double fai_T_x=0;
double genxinlv_x=0.1;

double accelerate_theory_robot_1_x=0;
double accelerate_theory_robot_1_y=0;
double accelerate_theory_robot_1_x_last=0;
double accelerate_theory_robot_1_y_last=0;

double accelerate_theory_robot_2_x=0;
double accelerate_theory_robot_2_y=0;
double accelerate_theory_robot_2_x_last=0;
double accelerate_theory_robot_2_y_last=0;

double velocity_theory_robot_1_x_last=0;
double velocity_theory_robot_1_y_last=0;

double velocity_theory_robot_2_x_last=0;
double velocity_theory_robot_2_y_last=0;

double position_theory_robot_1_x_last=0;
double position_theory_robot_1_y_last=0;

double position_theory_robot_2_x_last=0;
double position_theory_robot_2_y_last=0;

double Force_mark_x=0;
double Force_mark_y=0;
//double Desire_force=40;
double rotation_Z_T=0;
double rotation_Y_T=0;

//Ke和Ke_dot
double Ke_robot_1_x=50;
double Ke_robot_1_y=50;
double Ke_robot_2_x=50;
double Ke_robot_2_y=50;
double Ke_dot_robot_1_x=0;
double Ke_dot_robot_1_y=0;
double Ke_dot_robot_2_x=0;
double Ke_dot_robot_2_y=0;
//Fd记录
double desire_force_robot_1_x_last=0;
double desire_force_robot_1_y_last=0;
double desire_force_robot_2_x_last=0;
double desire_force_robot_2_y_last=0;
double desire_force_robot_1_x_dot_last=0;
double desire_force_robot_1_y_dot_last=0;
double desire_force_robot_2_x_dot_last=0;
double desire_force_robot_2_y_dot_last=0;
double desire_force_robot_1_x_dot=0;
double desire_force_robot_1_y_dot=0;
double desire_force_robot_2_x_dot=0;
double desire_force_robot_2_y_dot=0;
double desire_force_robot_1_x_dotdot=0;
double desire_force_robot_1_y_dotdot=0;
double desire_force_robot_2_x_dotdot=0;
double desire_force_robot_2_y_dotdot=0;
//滑动值变量
//滑动取值
double K_xx_1 = 0;
double K_yy_1 = 0;

double K_xx_2_04=0;
double K_xx_2_03=0;
double K_xx_2_02=0;
double K_xx_2_01=0;

double K_yy_2_04=0;
double K_yy_2_03=0;
double K_yy_2_02=0;
double K_yy_2_01=0;

double Velocity_robot_1_01_filter[6]={};
double Velocity_robot_1_02_filter[6]={};
double Velocity_robot_1_03_filter[6]={};
double Velocity_robot_1_04_filter[6]={};
double Velocity_robot_1_05_filter[6]={};
double Velocity_robot_1_06_filter[6]={};

double Velocity_robot_1_x_filter[20]={};
double Velocity_robot_1_y_filter[20]={};
double Velocity_robot_2_x_filter[20]={};
double Velocity_robot_2_y_filter[20]={};
int    button_filter[20] ={};

double AXIS_01_position=0;
double AXIS_02_position=0;
double AXIS_03_position=0;
double AXIS_04_position=0;
double AXIS_05_position=0;
double AXIS_06_position=0;
double AXIS_07_position=0;
double AXIS_08_position=0;
double AXIS_09_position=0;
double AXIS_10_position=0;
double AXIS_11_position=0;
double AXIS_12_position=0;

double AXIS_01_position_last=0;
double AXIS_02_position_last=0;
double AXIS_03_position_last=0;
double AXIS_04_position_last=0;
double AXIS_05_position_last=0;
double AXIS_06_position_last=0;
double AXIS_07_position_last=0;
double AXIS_08_position_last=0;
double AXIS_09_position_last=0;
double AXIS_10_position_last=0;
double AXIS_11_position_last=0;
double AXIS_12_position_last=0;

double *yanzheng_robot_1;
double *yanzheng_robot_2;

double position_theory_robot_1_x=0;
double position_theory_robot_1_y=0;
double position_theory_robot_2_x=0;
double position_theory_robot_2_y=0;

double desired_position_x_robot_1_middle = 0;
double desired_position_y_robot_1_middle = 0;
double desired_position_z_robot_1_middle = 0;

double AAA_1[3];
double AAA_2[3];
double BBB_1[3];
double BBB_2[3];

double X_end_robot_1[3];
double Y_end_robot_1[3];
double X_end_robot_2[3];
double Y_end_robot_2[3];
MMC_MODBUSREADHOLDINGREGISTERSTABLE_IN mbus_read_in;
MMC_MODBUSREADHOLDINGREGISTERSTABLE_OUT mbus_read_out;


//parameters
double Scaling_factor=0.1;
const double attimidance_M = 0.5;
const double attimidance_B_x_1 = 45;
const double attimidance_B_y_1 = 45;
const double ttttt = 0.01;
int filter_times_1_x=8;
int filter_times_1_y=8;
int filter_times_button = 10;


double F_low_x = 5;
double F_high_x = 15;
double F_low_y = 5;
double F_high_y = 15;
const double k_x = 0.1;
const double k_y = 0.1;
const double k_master_x = 0.2;
const double k_master_y = 0.2;
const double MV_low_x = 10;
const double MV_high_x = 30;
const double MV_low_y = 10;
const double MV_high_y = 30;

double F_0_x = 500.0;    // X方向期望力阈值
double F_0_y = 500.0;    // Y方向期望力阈值
double alpha_x = 0.1;    // X方向自适应参数
double alpha_y = 0.1;    // Y方向自适应参数
double gama_x = 0.01;    // X方向学习率
double gama_y = 0.01;    // Y方向学习率
double K_f_x = 0.5;      // X方向力增益
double K_f_y = 0.5;      // Y方向力增益
double t_current = 0.0;  // 当前时间
double delta_t = 0.001;  // 时间步长


double alpha_and_beta_x[2];
double alpha_and_beta_y[2];

double e_l_x = 0;
double e_l_y = 0;

double sita = 0.1;
//33.7603655130697	-44.6663511162382	73.4725129855259

//15.9192365425702	-26.0106604184745	43.9749227725557
//球心点位置  -2.92747038632252	-21.1916810360553	51.5109625833827
double eyeball_position_1[3];
double RCM[3];
double eyeball_position_2[3];
double Ball_center_x_1=0;
double Ball_center_y_1=0;
double Ball_center_z_1=0;
double Ball_center_x_2=0;
double Ball_center_y_2=0;
double Ball_center_z_2=0;
double velocity_theory_robot_1_x=0;
double velocity_theory_robot_1_y=0;

//输入机器人1  RCM位置
double desired_position_x_robot_1=0;
double desired_position_y_robot_1=0;
double desired_position_z_robot_1=0;
double origin_position_x;
double origin_position_y;
double origin_position_z;
double RCM_x_1;
double RCM_y_1;
double RCM_z_1;
//double desired_position_x_robot_2_middle=0;
//double desired_position_y_robot_2_middle=0;
//double desired_position_z_robot_2_middle=0;

//函数
class FuzzyController
{
public:
    // 模糊控制器主函数
    void calculateGains(double *K_f, double *K_i,
                        double lamuda_0, double sigma_0);
    double OUTPUT_SAMPLE_POINTS[202];

private:
    // 隶属度函数计算
    double evaluateCommonMembershipFcn(double x);
    void trimf(const double x[101], const double params[3], double y[101]);

    // 常量定义
    static const int8_t RULE_ANTECEDENTS[8];
    static const int8_t RULE_CONSEQUENTS[8];
    static const double TRIANGLE_PARAMS[6];
};

const double EXPONENTIAL_SIGMA = 0.08;
const double GAUSSIAN_SIGMA = 0.02;

double coefficient(double x, double low, double high, double k);

double sign(double x);

double u_caculate(double e, double e_dot, double M, double B, double k_i,
                  double alpha, double beta, double e_l, double sita);

void alpha_beta(double M, double B, double k_i, double output[2]);

double e_l_caculate(double delta_F, double k_f, double M, double beta, double dt, double e_l_last);

double admittance_control(double delta_F, double Xc, double Xc_dot, double u,
                         double k_f, double M, double B, double k_i);

double virtual_fixture(double eyeball_x, double eyeball_y, double eyeball_z,
                       double x, double y, double z, double R);

void Threshold_caculate(double Fe, double F_0, double t, double delta_t,
     double alpha, double K_f, double gama, double output[2]);

// Kalman Filter variables
//VectorXd x;	// object state 障碍物状态矩阵
//MatrixXd P;	// object covariance matrix 障碍物不确定性协方差
//VectorXd u;	// external motion 外部的运动
//MatrixXd F; // state transition matrix 状态转移矩阵
//MatrixXd H;	// measurement matrix 测量矩阵
//MatrixXd R;	// measurement covariance matrix 测量协方差矩阵
//MatrixXd I; // Identity matrix 单位矩阵
//MatrixXd Q;	// process covariance matrix 过程协方差矩阵
//
//vector<VectorXd> measurements; // 测量值

