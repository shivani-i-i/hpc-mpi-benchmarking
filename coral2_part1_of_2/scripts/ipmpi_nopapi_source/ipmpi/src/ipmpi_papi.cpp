#include <stdio.h>
#include <execinfo.h>

#include <limits.h> // INT_MIN and INT_MAX
#include "include/helper.h"

#include<assert.h>

#include <sys/time.h>

#include <chrono>
#include <immintrin.h>
#include <x86intrin.h>
#include <papi.h>
#include <sched.h>
using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;

#define START_TIME (long long int)duration_cast<microseconds>(start.time_since_epoch()).count()
#define END_TIME (long long int)duration_cast<microseconds>(end.time_since_epoch()).count()

#define BILLION 1000000000L
long long int duration;
long long int lat;
long long int program_time;
HRTimer program_end, program_start;
std::unordered_map<long, std::string> fmap;

// Used to log all MPI calls
// #define DEBUG

// #define START_FUNC

// Used to log #MPI calls
#define LOG_MPI_CALLS

bool want_matrix = 1; // to generate the communication matrix, set this boolean as 1.

int rank = -1;
const char *homedir;
static FILE *logger;
static FILE *info_file;
// static FILE *test_file;
// static FILE *node_file;
enum IpmpiEvent
{
  Error,
  Compute,
  Recv,
  Send,
  Bcast,
  Scatter,
  Gather
};
// const char *homedir;

// int *myarr, *mycountarr;

extern long long int *myarr, *mycountarr ,*mymaxarr, *freq_arr;
int comm_size = 0;
long BIN_SIZE = 102400;
std::vector<std::vector<long>> comm_matrix_sum, comm_matrix_max, comm_matrix_min, p2p_mat;
std::vector<std::vector<std::vector<int>>> comm_matrix_count;


std::unordered_map<std::string, int> log_calls;
std::unordered_map<std::string, int> log_calls_w_cs;

// For computing #sends per collective
std::unordered_map<std::string, std::unordered_map<int, std::unordered_map<int, int>>> sends;

std::string parent_func = "";
// static std::vector<std::vector<vector<long>>> comm_matrix_sum;

// std::vector<int> vals;
std::vector<std::vector<std::vector<long>>> comm_steps;

std::vector<std::vector<long>> sr_calls;

std::vector<std::vector<long>> send_calls;
// long total_calls=0;
long fid = 0;
long send_count = 0;
long scall = 0;




std::vector<std::tuple<std::string, long long int,long long int, int, int, int ,long long int, long long int>> trace;
std::vector<std::tuple<long long int, long long int, long long int>> net_trace;

pthread_t thread_id;
FILE *fptr;
char filename[256];
int NET_DONE=0;

//#define SYS_DIR "/sys/class/net/"
#define SYS_DIR "/sys/class/infiniband/mlx5_0/ports/1/counters"

// Function to read packets sent and received
void *readPackets(void *arg) {
    int core_id = 22; // Set the core ID to which you want to bind the process

    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);

    pid_t pid = getpid();
    if (sched_setaffinity(pid, sizeof(cpu_set_t), &cpuset) == -1) {
        perror("sched_setaffinity");
        return NULL;
    }


    char filename[256];
    FILE *file;
    long long int packets_sent, packets_received;
   long long int prev_packets_sent = 0, prev_packets_received = 0;
   //char* INTERFACE  = getenv("PROF_NIC");
    while (1) {
        if (NET_DONE==1) break;
        // Open tx_bytes file for reading
        sprintf(filename, "%s/port_xmit_data", SYS_DIR);
        file = fopen(filename, "r");
        if (file == NULL) {
            perror("Error opening tx_bytes file");
            exit(EXIT_FAILURE);
        }
        // Read packets sent
        if (fscanf(file, "%lld", &packets_sent) != 1) {
            perror("Error reading tx_bytes");
            exit(EXIT_FAILURE);
        }
        fclose(file);

        // Open rx_bytes file for reading
        sprintf(filename, "%s/port_rcv_data", SYS_DIR);
	file = fopen(filename, "r");
        if (file == NULL) {
            perror("Error opening rx_bytes file");
            exit(EXIT_FAILURE);
        }
        // Read packets received
        if (fscanf(file, "%lld", &packets_received) != 1) {
            perror("Error reading rx_bytes");
            exit(EXIT_FAILURE);
        }
        fclose(file);

	if (prev_packets_sent != 0 && prev_packets_received != 0) {
            long long int sent_diff = packets_sent - prev_packets_sent;
            long long int received_diff = packets_received - prev_packets_received;
            //printf("Increased Packets Sent: %lld, Increased Packets Received: %lld\n", sent_diff, received_diff);
            net_trace.push_back(std::make_tuple(current_timestamp(), sent_diff, received_diff ));
        }

        // Update previous values
        prev_packets_sent = packets_sent;
        prev_packets_received = packets_received;

        // Print packets sent and received
//        printf("Packets Sent: %lld, Packets Received: %lld\n", packets_sent, packets_received);

        // Sleep for 1 second
        usleep(100000);
	//sleep(1);
    }

    return NULL;
}



void logging(std::string str, int count, int type_size)
{
  void *array[10];
  char **strings;
  int size;
  size = backtrace(array, 10);
  strings = backtrace_symbols(array, size);
  if (strings != NULL)
  {
#ifdef DEBUG
    std::string func_name1 = getFunc(strings[1]);
    std::string func_name2 = getFunc(strings[2]);
    log_calls_w_cs[func_name1 + " " + func_name2]++;
    fprintf(logger, "%s @ %s %s %d %s %d\n", str.c_str(), strings[2], " Count: ", count, " TypeSize: ", type_size);
#endif
  }
  free(strings);
}
void logging_dst(std::string str, int count, int type_size, std::string type, int dst)
{
  void *array[10];
  char **strings;
  int size;

  size = backtrace(array, 10);
  strings = backtrace_symbols(array, size);
  if (strings != NULL)
  {
#ifdef DEBUG
    std::string func_name1 = getFunc(strings[1]);
    std::string func_name2 = getFunc(strings[2]);
    log_calls_w_cs[func_name1 + " " + func_name2]++;
    fprintf(logger, "%s @ %s %s %d %s %d %s %d\n", str.c_str(), strings[2], " Count: ", count, " TypeSize: ", type_size, type.c_str(), dst);
#endif
  }
  free(strings);
}
long initBinSize(char *ptr)
{
  long defaultBinSize = 102400, binSize = 0;
  if (ptr == NULL)
    return defaultBinSize;
  int digit = 0;
  for (int idx = 0; idx < std::strlen(ptr); idx++)
  {
    if (std::isdigit(ptr[idx]))
    {
      digit = ptr[idx] - '0';
      binSize = 10 * binSize + digit;
    }
    else
      return defaultBinSize;
  }
  // std::cout << "BIN_SIZE: "<<binSize << "\n";
  return binSize > 0 ? binSize : defaultBinSize;
}



/*
PAPI utils
*/
FILE *cptr;
char ctracefile[256];
int THRESHOLD=72000000; // for a 3.6ghz cpu; this means 20ms time period
int EventSet = PAPI_NULL, n_events=0;
long_long *values;
int PAPI_EVENT_TRACE = 0;

void handler(int eventSet, void *address, long_long overflow_vector, void *context)
{

    PAPI_read(EventSet, values);
    fprintf(cptr, "%lld,", current_timestamp());
    for (int i = 1; i < n_events + 1; i++)
    {
        if (i == n_events)
            fprintf(cptr, "%lld\n", values[i]);
        else
            fprintf(cptr, "%lld,", values[i]);
    }
    PAPI_reset(EventSet);
}

void handle_error(int retval, char* func){
    printf("error in %s with code %d", func, retval);
    exit(1);
}


int inp_events(int taskid)
{
    int no_events = 0, EventCode;
    char *events = getenv("EVENTS");

    char* dir = getenv("TRACE_DIR");
    if (dir == NULL){
      dir= "inter";
    }

    sprintf(ctracefile, "%s/trace-%d.txt", dir,  taskid);
    cptr = fopen(ctracefile, "w");
    if (cptr == NULL)
    {
        printf("Could not open file\n");
        return 1;
    }
    fprintf(cptr, "%s,", "timestamp"); 
    
    fprintf(cptr, "%s\n", events);

    // register events to papi
    char *event_name = strtok(events, ",");
    while (event_name != NULL)
    {
        no_events++;
        PAPI_event_name_to_code(event_name, &EventCode);
        if (PAPI_add_event(EventSet, EventCode) != PAPI_OK)
        {
            printf("%d\n", taskid);
            handle_error(PAPI_add_event(EventSet, EventCode), "PAPI_add_event");
        }
        event_name = strtok(NULL, ",");
    }
    n_events = no_events;
    return 0;
}


int line_size=4;
int MPI_Init(int *argc, char ***argv)
{
  // std::cout<<"init\n";
  parent_func = __FUNCTION__;
  // std::cout << "In Init\n";
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
  // Default BIN_SIZE for count matrix
  BIN_SIZE = initBinSize(getenv("BIN_SIZE"));
  // std::cout << "BIN_SIZE: " << BIN_SIZE << "\n";
  /********Get HOME directory*******/
  struct passwd *pw = getpwuid(getuid());
  homedir = pw->pw_dir;
  // Get the PROFILE_DIR to store the profile files
  char *PROFILE_DIR = getenv("PROFILE_DIR");

  int result = PMPI_Init(argc, argv);
  PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
  PMPI_Comm_size(MPI_COMM_WORLD, &comm_size);
  // init_lat(rank);

  char logName[100];

  char *INFO_DIR = getenv("INFO_DIR");
  char info_fname[200];
  sprintf(info_fname, "%s/info-%d.txt", INFO_DIR, rank);
  info_file = fopen(info_fname, "w");

  if (want_matrix == 1)
  {

    if (PROFILE_DIR != NULL)
    {
      // std::cout<<"PROFILE_DIR: "<<PROFILE_DIR<<"\n";
      sprintf(logName, "%s/ipmpi-%d.log", PROFILE_DIR, rank);
    }
    else
    {
      sprintf(logName, "%s/ipmpi_profiles/ipmpi-%d.log", homedir, rank);
    }
    // sprintf(test_fname,"/users/mtech/shivama/lbw_test/sample.txt");
    logger = fopen(logName, "w+");
    // std::cout << "In Init\n";
  }

  // Reset the communication matrix with -1 implying no communication initially
  int val = -1;
  reset_comm_matrix(comm_matrix_sum, val);
  reset_comm_matrix(comm_matrix_max, val);
  reset_comm_matrix(comm_matrix_min, val);
  reset_comm_matrix(p2p_mat, val);
  reset_count_matrix(comm_matrix_count);

  char* dir = getenv("TRACE_DIR");
  if (dir == NULL){
    dir= "inter";
  }
  sprintf(filename, "%s/comm_trace-%d.txt", dir, rank);
    fptr = fopen(filename, "w");
    if (fptr == NULL)
    {
        printf("Could not open file\n");
        return 1;
    }
    fprintf(fptr, "%s,", "func_name"); 
    fprintf(fptr, "%s,", "start");
    fprintf(fptr, "%s,", "end");
    fprintf(fptr, "%s,", "src");
    fprintf(fptr, "%s,", "dest");
    fprintf(fptr, "%s,", "tag");
    fprintf(fptr, "%s,", "msg_size");
    fprintf(fptr, "%s\n", "duration"); 



    int retval = PAPI_library_init(PAPI_VER_CURRENT);
    if (retval != PAPI_VER_CURRENT)
        printf("ERROR papi version\n");

    if (PAPI_create_eventset(&EventSet) != PAPI_OK)
        printf("ERROR real event set creation, %d\n", PAPI_create_eventset(&EventSet));

    /* required to add instructions event */
    if (PAPI_EVENT_TRACE == 1){
      int ref_cyc;
      PAPI_event_name_to_code("ref-cycles", &ref_cyc);
      if (PAPI_add_event(EventSet, ref_cyc) != PAPI_OK)
          handle_error(PAPI_add_event(EventSet, ref_cyc), "PAPI add event");

      inp_events(rank);
      /* Overflow function */
      retval = PAPI_overflow(EventSet, ref_cyc, THRESHOLD, 0, handler);
      if (retval != PAPI_OK)
          printf("ERROR overflow retval: %d\n", retval);
    }
    else{
      inp_events(rank);
    }

    values = (long_long *)malloc((n_events + 1) * sizeof(long_long));
    /* Start counting */
    if (PAPI_start(EventSet) != PAPI_OK)
        printf("ERROR start\n");


    if (rank % 32 == 0) {

      if (pthread_create(&thread_id, NULL, readPackets, NULL) != 0) {
        perror("Error creating thread");
        return EXIT_FAILURE;
    }
      fprintf(stderr, "IPMPI >>> --------- Beginning IPMPI Profiling -----------\n");
      
      program_start = HR::now();
      
    }

  return result;
}

int MPI_Init_thread(int *argc, char ***argv, int required, int *provided)
{
  // std::cout<<"init\n";
  parent_func = __FUNCTION__;
  // std::cout << "In Init\n";
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
  // Default BIN_SIZE for count matrix
  BIN_SIZE = initBinSize(getenv("BIN_SIZE"));
  // std::cout << "BIN_SIZE: " << BIN_SIZE << "\n";
  /********Get HOME directory*******/
  struct passwd *pw = getpwuid(getuid());
  homedir = pw->pw_dir;
  // Get the PROFILE_DIR to store the profile files
  char *PROFILE_DIR = getenv("PROFILE_DIR");

  int result = PMPI_Init_thread(argc, argv, required, provided);
  PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
  PMPI_Comm_size(MPI_COMM_WORLD, &comm_size);
  // init_lat(rank);

  char logName[100];

  char *INFO_DIR = getenv("INFO_DIR");
  char info_fname[200];
  sprintf(info_fname, "%s/info-%d.txt", INFO_DIR, rank);
  info_file = fopen(info_fname, "w");

  if (want_matrix == 1)
  {

    if (PROFILE_DIR != NULL)
    {
      // std::cout<<"PROFILE_DIR: "<<PROFILE_DIR<<"\n";
      sprintf(logName, "%s/ipmpi-%d.log", PROFILE_DIR, rank);
    }
    else
    {
      sprintf(logName, "%s/ipmpi_profiles/ipmpi-%d.log", homedir, rank);
    }
    // sprintf(test_fname,"/users/mtech/shivama/lbw_test/sample.txt");
    logger = fopen(logName, "w+");
    // std::cout << "In Init\n";
  }

  // Reset the communication matrix with -1 implying no communication initially
  int val = -1;
  reset_comm_matrix(comm_matrix_sum, val);
  reset_comm_matrix(comm_matrix_max, val);
  reset_comm_matrix(comm_matrix_min, val);
  reset_comm_matrix(p2p_mat, val);
  reset_count_matrix(comm_matrix_count);

  char* dir = getenv("TRACE_DIR");
  if (dir == NULL){
    dir= "inter";
  }
  sprintf(filename, "%s/comm_trace-%d.txt", dir, rank);
    fptr = fopen(filename, "w");
    if (fptr == NULL)
    {
        printf("Could not open file\n");
        return 1;
    }
    fprintf(fptr, "%s,", "func_name"); 
    fprintf(fptr, "%s,", "start");
    fprintf(fptr, "%s,", "end");
    fprintf(fptr, "%s,", "src");
    fprintf(fptr, "%s,", "dest");
    fprintf(fptr, "%s,", "tag");
    fprintf(fptr, "%s,", "msg_size");
    fprintf(fptr, "%s\n", "duration"); 



    int retval = PAPI_library_init(PAPI_VER_CURRENT);
    if (retval != PAPI_VER_CURRENT)
        printf("ERROR papi version\n");

    if (PAPI_create_eventset(&EventSet) != PAPI_OK)
        printf("ERROR real event set creation, %d\n", PAPI_create_eventset(&EventSet));

    /* required to add instructions event */
    if (PAPI_EVENT_TRACE == 1){
      int ref_cyc;
      PAPI_event_name_to_code("ref-cycles", &ref_cyc);
      if (PAPI_add_event(EventSet, ref_cyc) != PAPI_OK)
          handle_error(PAPI_add_event(EventSet, ref_cyc), "PAPI add event");

      inp_events(rank);
      /* Overflow function */
      retval = PAPI_overflow(EventSet, ref_cyc, THRESHOLD, 0, handler);
      if (retval != PAPI_OK)
          printf("ERROR overflow retval: %d\n", retval);
    }
    else{
      inp_events(rank);
    }

    values = (long_long *)malloc((n_events + 1) * sizeof(long_long));
    /* Start counting */
    if (PAPI_start(EventSet) != PAPI_OK)
        printf("ERROR start\n");


    if (rank % 32 == 0) {

      if (pthread_create(&thread_id, NULL, readPackets, NULL) != 0) {
        perror("Error creating thread");
        return EXIT_FAILURE;
    }
      fprintf(stderr, "IPMPI >>> --------- Beginning IPMPI Profiling -----------\n");
      
      program_start = HR::now();
      
    }

  return result;
}


int MPI_Finalize()
{

  PAPI_stop(EventSet, values);
  if(PAPI_EVENT_TRACE==0)
    fprintf(cptr, "%lld,", current_timestamp());
    for (int i = 1; i < n_events + 1; i++)
    {
        if (i == n_events)
            fprintf(cptr, "%lld\n", values[i]);
        else
            fprintf(cptr, "%lld,", values[i]);
    }
  fclose(cptr);
  char pname[MPI_MAX_PROCESSOR_NAME];
  int name_len;
  
  for (const auto& tuple : trace) {
        //std::fprintf(fptr, "%,%.2f,%s\n", std::get<0>(tuple), std::get<1>(tuple), std::get<2>(tuple).c_str());
        fprintf(fptr, "%s,%lld,%lld,%d,%d,%d,%d,%lld\n", std::get<0>(tuple).c_str(), std::get<1>(tuple), std::get<2>(tuple), std::get<3>(tuple), std::get<4>(tuple), std::get<5>(tuple), std::get<6>(tuple), std::get<7>(tuple));
  }
  fclose(fptr);
  MPI_Get_processor_name(pname, &name_len);
  
  fprintf(info_file, "%d %s\n", rank, pname);

  // for(auto &e: fmap){
  //   fprintf(info_file, "%d %s\n", e.first, e.second.c_str());
  //   // std::cout<<e.first<<" "<<e.second<<"\n";
  // }

  for (auto &e : comm_steps)
  {
    for (auto &vec : e)
    {
      // fprintf(info_file, "%d %d %d %d\n", vec[0], vec[1], vec[2], vec[3]);
      fprintf(info_file, "%d %d %d %d %ld\n", vec[0], vec[1], vec[2], vec[3], vec[4]);
    }
  }

  fprintf(info_file, "*\n");

  for (auto &e : sr_calls)
  {
    fprintf(info_file, "%d %d %d %d\n", e[0], e[1], e[2], e[3]);
  }

  fprintf(info_file, "*\n");

  for (auto &e : send_calls)
  {
    fprintf(info_file, "%ld %ld %ld %ld %ld %ld\n", e[0], e[1], e[2], e[3], e[4], e[5]);
  }

  fclose(info_file);
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In Finalize\n";
#endif
  // Logging comm_matrix:
  if (want_matrix)
  {
    std::string s, st;
    populateCommMatrix(comm_matrix_sum, s, "Communication Sum Matrix");
    fprintf(logger, "%s", s.c_str());
    populateCommMatrix(comm_matrix_max, s, "Communication Max Matrix");
    fprintf(logger, "%s", s.c_str());
    populateCommMatrix(comm_matrix_min, s, "Communication Min Matrix");
    fprintf(logger, "%s", s.c_str());
    populateCommMatrix(p2p_mat, s, "P2P Matrix");
    fprintf(logger, "%s", s.c_str());

    populateCountMatrix(comm_matrix_count, st, "Count Matrix");

    // fprintf(logger,"%s", s.c_str());
    fprintf(logger, "%s\n", st.c_str());

    // Logging MPI calls
    for (auto &x : log_calls)
    {
      fprintf(logger, "%s %d\n", x.first.c_str(), x.second);
    }
    fclose(logger);
  }

    
    char* INFO_DIR=getenv("INFO_DIR");

  MPI_Barrier(MPI_COMM_WORLD);
  if (rank == 0) {
      fprintf(stderr, "IPMPI >>> ---------- Done -----------\n");

    program_end = HR::now();
    program_time = (long long int)duration_cast<microseconds>(program_end - program_start).count();
    program_time /= 1000000;
    
    char exec_time[200];
    sprintf(exec_time, "%s/execution_time.txt", INFO_DIR);
    FILE *eta = fopen(exec_time, "w");
    fprintf(eta, "%lld", program_time);
    fclose(eta);
  }
  if (rank % 32 ==0){
    NET_DONE=1;
    pthread_join(thread_id, NULL);
    char net_file[512];
    sprintf(net_file, "%s/network_tracei_%d.txt", INFO_DIR, (int)(rank/32));
    FILE *netfptr = fopen(net_file, "w");

    for (const auto& tuple : net_trace) {
        //std::fprintf(fptr, "%,%.2f,%s\n", std::get<0>(tuple), std::get<1>(tuple), std::get<2>(tuple).c_str());
        fprintf(netfptr, "%lld,%lld,%lld\n", std::get<0>(tuple), std::get<1>(tuple), std::get<2>(tuple));
    }
    fclose(netfptr);


  }
  int res = PMPI_Finalize();
  return res;
}

int MPI_Send(const void *buffer, int count, MPI_Datatype datatype, int dest,
             int tag, MPI_Comm comm)
{
  // printf("MPI Send called\n");
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif

  // long fid=total_calls;
  send_count++;
  long total_calls = send_count;

  int size;
  PMPI_Type_size(datatype, &size); /* Compute size */

#ifdef START_FUNC
  std::cout << "In Send " << (size * count) << "\n";
#endif
  // Creating a p2p matrix
  p2p_mat[rank][dest] += p2p_mat[rank][dest] == -1 ? 1 + size * count : size * count;
  p2p_mat[dest][rank] += p2p_mat[dest][rank] == -1 ? 1 + size * count : size * count;

  std::vector<long> tmp = {total_calls, -1, 0, rank, dest, size * count}; // 0 is the step here, as there is only one step involved
  // temp_steps.push_back(tmp);

  // for(auto e: temp_steps){
  //   for(auto a: e)
  //     std::cout<<a<<" ";
  // }

  //lat = get_lat();

  auto start = HR::now(); 
  long long int stime = (long long int)duration_cast<microseconds>(start.time_since_epoch()).count();
  int result = PMPI_Send(buffer, count, datatype, dest, tag, comm);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  long long int etime = (long long int)duration_cast<microseconds>(end.time_since_epoch()).count();
  addToTrace(stime, etime, rank, dest, tag, size * count);


#ifdef DEST_LOG
  logging_dst("MPI_Send", count, size, " Dst: ", dest);
#endif
  // comm_steps.push_back(temp_steps);
  send_calls.push_back(tmp);
  return result;
}

int MPI_Recv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
             MPI_Comm comm, MPI_Status *status)
{
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif

  int actual_count, size;
  PMPI_Type_size(datatype, &size);                 /* Compute size */
  // PMPI_Get_count(status, datatype, &actual_count); /* Compute count */

  auto start = HR::now(); 
  long long int stime = (long long int)duration_cast<microseconds>(start.time_since_epoch()).count();

  int result = PMPI_Recv(buf, count, datatype, source, tag, comm, status);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  long long int etime = (long long int)duration_cast<microseconds>(end.time_since_epoch()).count();
  addToTrace(stime, etime, source, rank, tag, size * count);


  //PMPI_Type_size(datatype, &size);                 /* Compute size */
  //PMPI_Get_count(status, datatype, &actual_count); /* Compute count */
#ifdef DEST_LOG
  logging_dst("MPI_Recv", count, size, " Src: ", source);
#endif
  return result;
}

int MPI_Isend(const void *buffer, int count, MPI_Datatype datatype, int dest,
              int tag, MPI_Comm comm, MPI_Request *request)
{
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In " << parent_func << "\n";
#endif
  // std::cout << "In Send\n";
  send_count++;
  long total_calls = send_count;

  int size;
  PMPI_Type_size(datatype, &size); /* Compute size */

  // Creating a p2p matrix
  p2p_mat[rank][dest] += p2p_mat[rank][dest] == -1 ? 1 + size * count : size * count;
  p2p_mat[dest][rank] += p2p_mat[dest][rank] == -1 ? 1 + size * count : size * count;

  // std::vector<std::vector<long> > temp_steps;
  std::vector<long> tmp = {total_calls, -1, 0, rank, dest, size * count}; // 0 is the step here, as there is only one step involved
  // temp_steps.push_back(tmp);

  
  auto start = HR::now(); 
  long long int stime = (long long int)duration_cast<microseconds>(start.time_since_epoch()).count();
  int result = PMPI_Isend(buffer, count, datatype, dest, tag, comm, request);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  long long int etime = (long long int)duration_cast<microseconds>(end.time_since_epoch()).count();
  addToTrace(stime, etime, rank, dest, tag, size * count);
 
#ifdef DEST_LOG
  logging_dst("MPI_Isend", count, size, " Dst: ", dest);
#endif
  // comm_steps.push_back(temp_steps);
  send_calls.push_back(tmp);
  return result;
}
int MPI_Irecv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
              MPI_Comm comm, MPI_Request *request)
{
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
  int actual_count, size;

  auto start = HR::now(); 
  long long int stime = (long long int)duration_cast<microseconds>(start.time_since_epoch()).count();

  int result = PMPI_Irecv(buf, count, datatype, source, tag, comm, request);

    auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  long long int etime = (long long int)duration_cast<microseconds>(end.time_since_epoch()).count();
  addToTrace(stime, etime, source, rank, tag, size * count);


  // PMPI_Get_count(status, datatype, &actual_count); /* Compute count */
#ifdef DEST_LOG
  logging_dst("MPI_Irecv", count, size, " Src: ", source);
#endif
  return result;
}

int MPI_Sendrecv(const void *sendbuf, int sendcount, MPI_Datatype sendtype, int dest, int sendtag,
                 void *recvbuf, int recvcount, MPI_Datatype recvtype, int source, int recvtag, MPI_Comm comm, MPI_Status *status)
{
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In " << parent_func << "\n";
#endif

  scall++;

  long total_calls = scall;
  std::string fname = "sendrecv";
  // fmap[total_calls]=fname;
  int sendtype_size;
  PMPI_Type_size(sendtype, &sendtype_size); /* Compute size */

  // Creating a p2p matrix
  p2p_mat[rank][dest] += p2p_mat[rank][dest] == -1 ? 1 + sendcount * sendtype_size : sendcount * sendtype_size;
  p2p_mat[dest][rank] += p2p_mat[dest][rank] == -1 ? 1 + sendcount * sendtype_size : sendcount * sendtype_size;

  std::vector<long> tmp = {total_calls, rank, dest, sendcount * sendtype_size}; // 0 is the step here, as there is only one step involved

  addToTrace(-1, -1, rank, dest, -1, sendcount * sendtype_size);
  // fprintf(logger,"%s", "MPI_SendRecv\n");
  // logging("MPI_SendRecv", sendcount, sendtype_size);
#ifdef DEST_LOG
  logging_dst("MPI_Sendrecv", sendcount, sendtype_size, " Dst: ", dest);
#endif
  int result = PMPI_Sendrecv(sendbuf, sendcount, sendtype, dest, sendtag, recvbuf, recvcount, recvtype, source, recvtag, comm, status);
  // fprintf(logger,"%d %d\n", rank, status->MPI_SOURCE);
  // comm_steps.push_back(temp_steps);
  sr_calls.push_back(tmp);

  return result;
}

int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype, int root,
              MPI_Comm comm)
{
  std::vector<std::vector<long>> temp_steps;
  fid++;
  long total_calls = fid;
  std::string fname = "bcast";
  fmap[total_calls] = fname;
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In " << parent_func << "\n";
#endif
  MPI_Aint nbytes = 0;
  int type_size;
  PMPI_Type_size(datatype, &type_size); /* Compute size */
  nbytes = type_size * count;
  /* Profiling Starts */
  if ((nbytes > 0) && (comm_size > 1))
  {
    if ((nbytes < MPIR_CVAR_BCAST_SHORT_MSG_SIZE) || ((comm_size < MPIR_CVAR_BCAST_MIN_PROCS)))
    {
      // Condition: nbytes < 12KB || comm_size < 8
      // fprintf(logger, "%s", "MPI_Bcast_intra_binomial\n");
#ifdef DEST_LOG
      logging_dst("MPI_Bcast_intra_binomial", count, type_size, " Root: ", root);
#endif
      profile_Bcast_intra_binomial(root, type_size, count, temp_steps, total_calls);
      // profile_Bcast_intra_binomial(root, type_size, count);
    }
    else
    {
      if ((nbytes < MPIR_CVAR_BCAST_LONG_MSG_SIZE) && !(comm_size & (comm_size - 1)))
      {
        // Condition: nbytes < 512KB && comm_size is pof2
        // fprintf(logger, "%s", "MPI_Bcast_intra_scatter_recursive_doubling_allgather\n");
        // logging("MPI_Bcast_intra_scatter_recursive_doubling_allgather", count, type_size);
#ifdef DEST_LOG
        logging_dst("MPI_Bcast_intra_scatter_recursive_doubling_allgather", count, type_size, " Root: ", root);
#endif
        profile_Bcast_intra_scatter_recursive_doubling_allgather(root, type_size, count, temp_steps, total_calls);
      }
      else
      {
        // Implement profile_Bcast_intra_scatter_ring_allgather
#ifdef DEST_LOG
        logging_dst("MPI_Bcast_intra_scatter_ring_allgather", count, type_size, " Root: ", root);
#endif
        // logging("MPI_Bcast_intra_scatter_ring_allgather", count, type_size);
        // fprintf(logger, "%s", "MPI_Bcast_intra_scatter_ring_allgather\n");
        profile_Bcast_intra_scatter_ring_allgather(root, type_size, count, temp_steps, total_calls);
      }
    }
  }

  auto start = HR::now(); 

  int result = PMPI_Bcast(buffer, count, datatype, root, comm);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  parent_func= __func__;
  addToTrace(START_TIME,END_TIME, -1, -1, fid, nbytes);

  // int result=0;
  comm_steps.push_back(temp_steps);

  // fprintf(stderr, "[%d] bcast %d %d\n", rank, count * size, root);
  // fprintf(logger,"%d %d %d %d\n", rank, Bcast, count * size, root);
  return result;
}
/* Some problem needs to be fixed */
int MPI_Scatter(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
                MPI_Comm comm)
{
  std::vector<std::vector<long>> temp_steps;
  fid++;
  long total_calls = fid;
  std::string fname = "scatter";
  fmap[total_calls] = fname;
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In " << parent_func << "\n";
#endif
  int sendtype_size, recvtype_size;

  auto start = HR::now(); 

  int result = PMPI_Scatter(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                            recvtype, root, comm);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  parent_func= __func__;

 addToTrace(START_TIME,END_TIME, -1, -1, fid,sendcount + recvcount); 

  PMPI_Type_size(sendtype, &sendtype_size); /* Compute size */
  PMPI_Type_size(recvtype, &recvtype_size); /* Compute size */
  profile_Scatter_binomial(root, sendtype_size, sendcount, recvtype_size, recvcount, temp_steps, total_calls);
  // logging("MPI_Scatter_Binomial", sendcount, sendtype_size);
#ifdef DEST_LOG
  logging_dst("MPI_Scatter_Binomial", sendcount, sendtype_size, " Root: ", root);
#endif
  // fprintf(stderr, "[%d] scatter %d %d\n", rank, sendcount * size, root);
  // fprintf(logger,"%d %d %d %d\n", rank, Scatter, sendcount * size, root);
  comm_steps.push_back(temp_steps);
  // int result=0;
  return result;
}

int MPI_Gather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
               void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
               MPI_Comm comm)
{
  std::vector<std::vector<long>> temp_steps;
  fid++;
  long total_calls = fid;
  std::string fname = "gather";
  fmap[total_calls] = fname;
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In " << parent_func << "\n";
#endif
  profile_Gather_binomial(root, sendtype, sendcount, recvtype, recvcount, temp_steps, total_calls);
  
  auto start = HR::now(); 

  int result = PMPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                           recvtype, root, comm);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  parent_func= __func__;
  addToTrace(START_TIME,END_TIME, -1, -1, fid, sendcount + recvcount);
  


  int sendtype_size;
  PMPI_Type_size(sendtype, &sendtype_size);
  // logging("MPI_Gather_Binomial", sendcount, sendtype_size);
#ifdef DEST_LOG
  logging_dst("MPI_Gather_Binomial", sendcount, sendtype_size, " Root: ", root);
#endif
  // fprintf(logger,"MPI_Gather_Binomial\n");
  comm_steps.push_back(temp_steps);
  // int result=0;
  return result;
}
/*********************** START OF TUSHAR's Code ***********************************/

// Change function body from here
int MPI_Reduce(const void *sendbuf, void *recvbuf, int count, MPI_Datatype datatype,
               MPI_Op op, int root, MPI_Comm comm)
{
  std::vector<std::vector<long>> temp_steps;
  fid++;
  long total_calls = fid;
  std::string fname = "reduce";
  fmap[total_calls] = fname;
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "in reduce\n";
#endif
  int type_size;

  auto start = HR::now(); 

  int result = PMPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  parent_func= __func__;

  addToTrace(START_TIME,END_TIME, -1, -1, fid, count);
  // int result=0;
  PMPI_Type_size(datatype, &type_size); /* Compute size */

  int pof2 = (int)pow(2, (int)log2(comm_size));
  if ((count * type_size > MPIR_CVAR_REDUCE_SHORT_MSG_SIZE) &&
      (HANDLE_GET_KIND(op) == HANDLE_KIND_BUILTIN) && (count >= pof2))
  {
    /* do a reduce-scatter followed by gather to root. */
    // Condition: count*type_size > 2KB and Built-in Op and count >=pof2
    profile_Reduce_intra_reduce_scatter_gather(datatype, root, count, temp_steps, total_calls);
    // fprintf(logger,"MPI_reduce_scatter_gather\n");
    // logging("MPI_reduce_scatter_gather", count, type_size);
#ifdef DEST_LOG
    logging_dst("MPI_reduce_scatter_gather", count, type_size, " Root: ", root);
#endif
  }
  else
  {
    /* use a binomial tree algorithm */
    profile_Reduce_intra_binomial(datatype, root, count, op, temp_steps, total_calls);
    // fprintf(logger,"MPI_reduce_intra_binomial\n");
#ifdef DEST_LOG
    logging_dst("MPI_reduce_intra_binomial", count, type_size, " Root: ", root);
#endif
    // logging("MPI_reduce_intra_binomial", count, type_size);
  }
  // profile_Reduce_intra_reduce_scatter_gather(datatype, root, count, temp_steps, total_calls);
  comm_steps.push_back(temp_steps);
  // fprintf(logger,"MPI_Reduce\n");
  return result;
}

int MPI_Allgather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                  void *recvbuf, int recvcount, MPI_Datatype recvtype, MPI_Comm comm)
{
  std::vector<std::vector<long>> temp_steps;
  fid++;
  long total_calls = fid;
  std::string fname = "allgather";
  fmap[total_calls] = fname;
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In " << parent_func << "\n";
#endif
  MPI_Aint tot_bytes;
  // papi_log_compute();
  int type_size;
  PMPI_Type_size(recvtype, &type_size); /* Compute size */
  // Implement our algorithm for profiling the code:
  tot_bytes = (MPI_Aint)recvcount * comm_size * type_size;
  if ((tot_bytes < MPIR_CVAR_ALLGATHER_LONG_MSG_SIZE) && !(comm_size & (comm_size - 1)))
  {
    // Condition: tot_bytes < 512KB and np is pof2
    // Intra_recursive_doubling
    profile_Allgather_intra_recursive_doubling(recvcount, type_size, temp_steps, total_calls);
    // fprintf(logger,"%s", "Allgather_RD\n");
    logging("Allgather_RD", sendcount, type_size);
  }
  else if (tot_bytes < MPIR_CVAR_ALLGATHER_SHORT_MSG_SIZE)
  {
    // Condition: tot_bytes < 80KB
    // INTRA_BRUCKS
    profile_Allgather_intra_brucks(recvcount, type_size, temp_steps, total_calls);
    // fprintf(logger,"%s", "Allgather_Brucks\n");
    logging("Allgather_Brucks", sendcount, type_size);
  }
  else
  {
    // INTRA_RING
    profile_Allgather_intra_ring(recvcount, type_size, temp_steps, total_calls);
    // fprintf(logger, "%s", "Allgather_Ring\n");
    logging("Allgather_Ring", sendcount, type_size);
  }


  auto start = HR::now(); 

  int result = PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                              recvtype, comm);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  parent_func= __func__;
  addToTrace(START_TIME,END_TIME, -1, -1, fid, tot_bytes);


  // printf("result: %d\n", result);
  // int result=0;
  comm_steps.push_back(temp_steps);
  // fprintf(logger, "MPI_Allgather\n");
  return result;
}

int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count, MPI_Datatype datatype,
                  MPI_Op op, MPI_Comm comm)
{

	if (comm != MPI_COMM_WORLD){
		int result = PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);
		return result;
	}
  std::vector<std::vector<long>> temp_steps;
  fid++;
  long total_calls = fid;
  std::string fname = "allreduce";
  fmap[total_calls] = fname;
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In " << parent_func << "\n";
#endif
  int type_size;
  int pof2 = (int)pow(2, (int)log2(comm_size));
  PMPI_Type_size(datatype, &type_size); /* Compute size */
  MPI_Aint nbytes = 0;
  nbytes = type_size * count;
  if ((nbytes <= MPIR_CVAR_ALLREDUCE_SHORT_MSG_SIZE) ||
      (HANDLE_GET_KIND(op) != HANDLE_KIND_BUILTIN) || (count < pof2))
  {
    // nbytes <= 2KB || count < pof2
    profile_Allreduce_intra_recursive_doubling(count, type_size, temp_steps, total_calls);
    // fprintf(logger,"%s", "Allreduce_intra_recursive_doubling\n");
    logging("Allreduce_intra_recursive_doubling", count, type_size);
    // fprintf(logger,"%s %d %s", "Allreduce_intra_recursive_doubling ", count , "\n");
  }
  else
  {
    profile_Allreduce_intra_reduce_scatter_allgather(count, type_size, temp_steps, total_calls);
    logging("Allreduce_intra_reduce_scatter_allgather", count, type_size);
    // fprintf(logger,"%s %d %d %s", "Allreduce_intra_reduce_scatter_allgather - Count: ", count , " ", type_size, "\n");
  }

  auto start = HR::now(); 

  int result = PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  parent_func= __func__;
    addToTrace(START_TIME,END_TIME, -1, -1, fid, nbytes);


  // int result=0;
  comm_steps.push_back(temp_steps);
  // fprintf(logger, "MPI_Allreduce\n");

  return result;
}
int MPI_Alltoall(const void *sendbuf, int sendcount, MPI_Datatype sendtype, void *recvbuf,
                 int recvcount, MPI_Datatype recvtype, MPI_Comm comm)
{
  std::vector<std::vector<long>> temp_steps;
  fid++;

  long total_calls = fid;
  std::string fname = "alltoall";
  fmap[total_calls] = fname;
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
#ifdef START_FUNC
  std::cout << "In " << parent_func << "\n";
#endif
  int sendtype_size, nbytes;
  PMPI_Type_size(sendtype, &sendtype_size); /* Compute size */
  nbytes = sendtype_size * sendcount;

  if (sendbuf == MPI_IN_PLACE)
  {
    profile_Alltoall_intra_pairwise_sendrecv_replace(sendtype, recvtype, sendcount, recvcount, temp_steps, total_calls);
    fprintf(logger, "%s", "Alltoall_intra_pairwise_sendrecv_replace\n");
  }
  else if ((nbytes <= MPIR_CVAR_ALLTOALL_SHORT_MSG_SIZE) && (comm_size >= 8))
  {
    profile_Alltoall_intra_brucks(sendtype, recvtype, sendcount, recvcount, temp_steps, total_calls);
    fprintf(logger, "%s", "Alltoall_intra_brucks\n");
  }
  else if (nbytes <= MPIR_CVAR_ALLTOALL_MEDIUM_MSG_SIZE)
  {
    profile_Alltoall_intra_scattered(sendtype, recvtype, sendcount, recvcount, temp_steps, total_calls);
    fprintf(logger, "%s", "Alltoall_intra_scattered\n");
  }
  else
  {
    profile_Alltoall_intra_pairwise(sendtype, recvtype, sendcount, recvcount, temp_steps, total_calls);
    fprintf(logger, "%s", "Alltoall_intra_pairwise\n");
  }

  // profile_Alltoall_intra_scattered(sendtype, recvtype, sendcount, recvcount, temp_steps, total_calls);
  
  auto start = HR::now(); 

  int result = PMPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                             recvtype, comm);

  auto end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  
  parent_func= __func__;
  addToTrace(START_TIME,END_TIME, -1, -1, fid, nbytes);

  // int result=0;
  comm_steps.push_back(temp_steps);
  // fprintf(logger, "MPI_Alltoall\n");
  return result;
}

int MPI_Barrier(MPI_Comm comm)
{
  parent_func = __FUNCTION__;
#ifdef LOG_MPI_CALLS
  log_calls[__FUNCTION__]++;
#endif
  // Profile Barrier
  // profile_Barrier();
  int result = PMPI_Barrier(comm);

  return result;
}
