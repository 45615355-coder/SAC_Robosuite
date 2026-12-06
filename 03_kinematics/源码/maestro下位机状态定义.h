double Vector_Force_X_1[2400]={};
double Vector_Force_Y_1[2400]={};
double Vector_Force_X_2[2400]={};
double Vector_Force_Y_2[2400]={};

double Vector_Ke_X_1[2400]={};
double Vector_Ke_Y_1[2400]={};
double Vector_Ke_X_2[2400]={};
double Vector_Ke_Y_2[2400]={};

double Vector_u_X_1[2400]={};
double Vector_u_Y_1[2400]={};
double Vector_u_X_2[2400]={};
double Vector_u_Y_2[2400]={};

double Vector_velocity_X_1[2400]={};
double Vector_velocity_Y_1[2400]={};
double Vector_velocity_X_2[2400]={};
double Vector_velocity_Y_2[2400]={};

double Vector_RCM_x_1[2400]={};
double Vector_RCM_y_1[2400]={};
double Vector_RCM_z_1[2400]={};
double Vector_RCM_x_2[2400]={};
double Vector_RCM_y_2[2400]={};
double Vector_RCM_z_2[2400]={};

double Vector_end_x_1[2400]={};
double Vector_end_y_1[2400]={};
double Vector_end_z_1[2400]={};

double Vector_derForce_X_1[2400]={};
double Vector_derForce_Y_1[2400]={};
double Vector_derForce_X_2[2400]={};
double Vector_derForce_Y_2[2400]={};

double Vector_position_theory_X_1[2400]={};
double Vector_position_theory_Y_1[2400]={};
double Vector_position_theory_X_2[2400]={};
double Vector_position_theory_Y_2[2400]={};

double Vector_K_f_x[2400]={};
double Vector_K_i_x[2400]={};
double Vector_K_f_y[2400]={};
double Vector_K_i_y[2400]={};

double Vector_el_x[2400]={};
double Vector_el_y[2400]={};
////函数包区域
//////////////////
void 	MainInit();
int  	CallbackFunc(unsigned char* recvBuffer, short recvBufferSize,void* lpsock);
int  	OnRunTimeError(const char *msg,  unsigned int uiConnHndl, unsigned short usAxisRef, short sErrorID, unsigned short usStatus) ;
void 	ReadAllInputData();
int 	SILCallBackFun_TOTAL(void);
int 	SILCallBackFun(void);
void 	ModbusWrite_Received() ;
void 	Emergency_Received(unsigned short usAxisRef, short sEmcyCode) ;
void 	Command_clear();
void 	MachineSequences();
void 	MainClose();
void 	sort_max_X_Y_Z(double x,double y,double z);
void	sort_max_RCM(double x,double y,double z);
void 	MachineSequencesInit();
void 	EnableMachineSequencesTimer(int TimerCycle);
void 	TerminateApplication(int iSigNum);
void 	BackgroundProcesses();
void 	MachineSequencesTimer(int iSig);//状态机函数
void 	step_control();
int  	Emerg_Stop();
void 	giCommand_clear();
void 	X_Y_Z_scaling_2();
void 	RCM_scaling_2();
void 	X_Y_Z_power_on();
void 	X_Y_Z_power_on_velocity();
void 	RCM_power_on();
void 	RCM_power_on_velocity();
void 	RCM_motor_power_off();
void 	RCM_scaling_3();
void 	RCM_PVT_motion();
void	PVT_RCM_INint();
void 	exit_mode_1();
void   	Exit_mode_16();
void   	X_Y_Z_Exit_mode_16();
void   	RCM_Exit_mode_16();
void 	axis_move_to_0();
void 	All_motor_power_on();
void	homing_10000();
void	MachineSequencesClose();
void 	SILCallBack_RCM_2( );
int     SILCallBackFun_3(void);
int 	SILCallBackFun_8(void);
void 	SILCallBack_RCM_1_1( );
void 	RCM_scaling_feed();
void 	RCM_scaling_mov0();
void   	Date_save_103();

void LimitDetection(int *RetLimit);//在返回的数组RetLimit[6]中，数组索引对应电机1~6标号，其中数组处返回0说明正常，返回1或-1证明电机超限，分别对应正限位和负限位

///////全局变量（矩阵区域）

double 	X_V[7]={0 ,0 ,0 ,0 ,0 ,0 ,0};
double 	DataArrayStart1[7]={0 ,0 ,0 ,0, 0, 0, 0};



int 	motor_move=0;
double speed_T_0[7]={0 ,0 ,0 ,0, 0, 0, 0};
double speed_T_1[7]={0 ,0 ,0 ,0, 0, 0, 0};
double speed_T_04[7]={0 ,0 ,0 ,0, 0, 0, 0};
double speed_T_03[7]={0 ,0 ,0 ,0, 0, 0, 0};
double speed_T_02[7]={0 ,0 ,0 ,0, 0, 0, 0};
double speed_T_01[7]={0 ,0 ,0 ,0, 0, 0, 0};




int  RCM_311,RCM_322,RCM_333;



double  dTable1[80];

////预定义区
#define 	MAX_AXES				7
#define 	FALSE					0
#define 	TRUE					1
#define		TIMER_CYCLE				20		// Cycle time of the main sequences timer, in ms
#define   	PII             			3.1415926






/////////////////
///标志位区域
int     SIL_flag=0;  //中断内部Case变量。
int		SubState_SIL=1;
int     SIL_count=0;

int    RCM_count=-1;

int     SIL_count_T=0;
double		RCM_Scaling;
int 	giTerminate;
int  	TS_FLAG=0;
int  	mode_State;
int     Exit_flag=1;
int     XYZ_motor_on=0;
int     RCM_motor_on=0;
int     ALL_motor_on=0;

// 临时测试数据
double POSI_11=0;


/////////////////////////////全局变量区域
int 		giStatus;
int			giReentrance;		// Used to detect reentrancy to the main timer function

unsigned int X_Y_Z_stemp=0;//用于记录X_Y_Z主手运动指令
int         X_Y_Z_stemp_T=0;
int         start_flag=0;
double 		X_start_position;
double 		Y_start_position;
double 		Z_start_position;
double		delta_x_master_last = 0;
double		delta_y_master_last = 0;
double		delta_z_master_last = 0;
double 		X_giTarPos ;
double  	Y_giTarPos ;
double  	Z_giTarPos ;

double 		X_global;
double 		Y_global;
double 		Z_global;
int 		main_state1_1=0 ;
int  		prev_state1_1=0;

//case 区域
int			giSubState2=1;
int			giSubState3=1;
int			giSubState1;



enum eMainStateMachines						// TODO: Change names of state machines to reflect dedicated project
{
	eIDLE		= 	0,
	eSM1 		= 	1,						// Main state machine #1
	eSM2		= 	2,						// Main state machine #2
} ;


enum eSubStateMachine_1						// TODO: Change names of sub-state machines.
{
	eSubState_SM1_1 = 1,
	eSubState_SM1_2 = 2,                    //子状态位变量值
	eSubState_SM1_3 = 3,
	eSubState_SM1_4 = 4,
	eSubState_SM1_5 = 5,
	eSubState_SM1_6 = 6,
	eSubState_SM1_7 = 7,
	eSubState_SM1_8 = 8,
	eSubState_SM1_9 = 9,
	eSubState_SM1_10 = 10,
	eSubState_SM1_11 = 11,
	eSubState_SM1_12 = 12,
	eSubState_SM1_13 = 13,
	eSubState_SM1_14 = 14,
	eSubState_SM1_15 = 15,
	eSubState_SM1_16 = 16,
	eSubState_SM1_17 = 17,
	eSubState_SM1_18 = 18,
	eSubState_SM1_19 = 19,
};




CMMCRTSingleAxis cAxis[MAX_AXES] ;
MMC_CONNECT_HNDL gConnHndl ;
CMMCConnection cConn ;
CMMCHostComm	cHost ;
MMC_MOTIONPARAMS_SINGLE 	stSingleDefault ;	// Single axis default data
MMC_MOTIONPARAMS_SINGLE 	FuyangDefault ;	// Fuyang axis default data
MMC_MOTIONPARAMS_GROUP		stVectorDefault ;
CMMCGroupAxis	cVector,RCM_Vector;
MMC_MODBUSWRITEHOLDINGREGISTERSTABLE_IN 	mbus_write_in;
MMC_GETSTATUSREGISTER_IN StatusIN; //error get in
MMC_GETSTATUSREGISTER_OUT StatusOUT;//error get out
MC_PATH_REF  PTReference;
MMC_HOMEDS402_IN			stDS402Home ;
CMMCDS401Axis				ds402[MAX_AXES];



CMMCDS401Axis								ds401;
unsigned long	lStatus;
int    	CntsPerForce=0;






//void 	Robot_3_inverse_solution(double RCM_X,double RCM_Y,double RCM_Z,double End_position_X,double End_position_Y,double End_position_Z, double r[6]	);

