#include <stdio.h>
#include <execinfo.h>

#include <limits.h> // INT_MIN and INT_MAX

#include <vector>
#include <string>
#include <cstring>
#include <unistd.h>
#include <pwd.h>
#include "mpi.h"
#include <assert.h>
#include <sys/time.h>
#include <immintrin.h>
#include <x86intrin.h>
#include<stdlib.h>
#include <chrono>
#include<papi.h>


#define PRE_MPI                       \
  int size;         \
  PMPI_Type_size(datatype, &size);         \
  int lat = get_lat();    \
  HRTimer start = HR::now(); 

#define POST_MPI    \
  HRTimer end = HR::now();  \
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  


using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;

long long int duration;

struct timeval te; 
long long int current_timestamp() {

    gettimeofday(&te, NULL); // get current time
    long long milliseconds = te.tv_sec*1000LL + te.tv_usec/1000; // calculate milliseconds
    // printf("milliseconds: %lld\n", milliseconds);
    return milliseconds;
}



/*
PAPI utils
*/
FILE *cptr;
char ctracefile[256];
int THRESHOLD=36000000; // for a 3.6ghz cpu
int EventSet = PAPI_NULL, n_events=0;
long_long *values;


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
    sprintf(ctracefile, "inter/trace-%d.txt", taskid);
    cptr = fopen(ctracefile, "w");
    if (cptr == NULL)
    {
        printf("Could not open file\n");
        return 1;
    }
    fprintf(cptr, "%s,", "timestamp"); 
    // fprintf(fptr, "%s,", "comm_intra");   //header for comm volume
    // fprintf(fptr, "%s,", "comm_inter");
    // fprintf(fptr, "%s,", "comm_remote");
    // write the event names on first line

    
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



unsigned int array[ 100 ];
#pragma optimize( "", off )
void init_lat(int rank){

  for ( int i = 0; i < 100; i++ )
    array[ i ] = i;
  _mm_clflush( &array[ 0 ] );
}
#pragma optimize( "", off )
long long int get_lat(){
  unsigned int tm = 0;
  register uint64_t time1, time2, time3, avg=0;
  for(int i=0;i<100;i++){
    time1 = __rdtscp( &tm ); /* set timer */
    time2 = __rdtscp( &array[ 0 ] ) - time1; /* array[0] is a cache miss */
    //printf( "miss latency = %lu \n", time2 );
    _mm_clflush( &array[ 0 ] );
    avg+= time2;

  }
  return (long long int)avg/100;

}

#pragma optimize( "", on )


std::vector<std::vector<long long int>> trace;

int line_size = 4;

void updateCommMatrix(int pair, int vol, int mem_lat, int type) {

  std::vector<long long int> temp(line_size+1, 0);
    temp[0] = current_timestamp();
    temp[1] = pair;
    temp[2] = vol;
    temp[3] = mem_lat;
    temp[4] = type;
    trace.push_back(temp);
  }
  
int rank;
int world_size;
FILE *fptr;
char filename[256];

int MPI_Init(int *argc, char ***argv)
{
  int result = PMPI_Init(argc, argv);
  
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  sprintf(filename, "inter/comm_trace-%d.txt", rank);
  fptr = fopen(filename, "w");
  if (fptr == NULL)
  {
      printf("Could not open file\n");
      return 1;
  }

  fprintf(fptr, "%s,", "timestamp"); 
  fprintf(fptr, "%s,", "pair"); 
  fprintf(fptr, "%s,", "msg_size");
    fprintf(fptr, "%s,", "mem_lat");
  fprintf(fptr, "%s\n", "duration");

  
   int retval = PAPI_library_init(PAPI_VER_CURRENT);
    if (retval != PAPI_VER_CURRENT)
        printf("ERROR papi version\n");

    if (PAPI_create_eventset(&EventSet) != PAPI_OK)
        printf("ERROR real event set creation, %d\n", PAPI_create_eventset(&EventSet));

    /* required to add instructions event */
    int ref_cyc;
    PAPI_event_name_to_code("ref-cycles", &ref_cyc);
    if (PAPI_add_event(EventSet, ref_cyc) != PAPI_OK)
        handle_error(PAPI_add_event(EventSet, ref_cyc), "PAPI add event");

    inp_events(rank);
    /* Overflow function */
    retval = PAPI_overflow(EventSet, ref_cyc, THRESHOLD, 0, handler);
    if (retval != PAPI_OK)
        printf("ERROR overflow retval: %d\n", retval);

    values = (long_long *)malloc((n_events + 1) * sizeof(long_long));
    /* Start counting */
    if (PAPI_start(EventSet) != PAPI_OK)
        printf("ERROR start\n");


  
  return result;
}

int MPI_Init_thread(int *argc, char ***argv, int required, int *provided)
{
  int result = PMPI_Init_thread(argc, argv, required, provided);
  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  sprintf(filename, "inter/comm_trace-%d.txt", rank);
  fptr = fopen(filename, "w");
  if (fptr == NULL)
  {
      printf("Could not open file\n");
      return 1;
  }

  fprintf(fptr, "%s,", "timestamp"); 
  fprintf(fptr, "%s,", "pair"); 
  fprintf(fptr, "%s,", "msg_size");
    fprintf(fptr, "%s,", "mem_lat");
  fprintf(fptr, "%s\n", "duration");

  
  return result;
}

int MPI_Isend(const void *buffer, int count, MPI_Datatype datatype, int dest,
             int tag, MPI_Comm comm, MPI_Request *request) {
	PRE_MPI;

	int result = PMPI_Isend(buffer, count, datatype, dest, tag, comm, request);
  POST_MPI;
  // using the type field for message latency
	updateCommMatrix(dest, size * count, lat, duration);
	return result;

}

int MPI_Irecv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
             MPI_Comm comm, MPI_Request * request) {
	PRE_MPI;
	int result = PMPI_Irecv(buf, count, datatype, source, tag, comm, request);
  POST_MPI;
	updateCommMatrix(source, size * count, lat, duration);
	return result;
}

int MPI_Send(const void *buffer, int count, MPI_Datatype datatype, int dest,
             int tag, MPI_Comm comm)
{
  PRE_MPI;
  int result = PMPI_Send(buffer, count, datatype, dest, tag, comm);
  POST_MPI;
  updateCommMatrix(dest, size * count, lat, duration);
  
  return result;
}



int MPI_Recv(void *buf, int count, MPI_Datatype datatype, int source, int tag,
             MPI_Comm comm, MPI_Status *status)
{
  PRE_MPI;
  int result = PMPI_Recv(buf, count, datatype, source, tag, comm, status);
  POST_MPI;
  updateCommMatrix(source, size * count, lat, duration);
  return result;
}


/*
For collectives, add 1 event for each rank, mark the pair as -1
Assumption is that during a collective, each rank will send the data to 3 ranks- local, remote and network
because we don't what algorithm is chosen and it is equally likely that any of the 3 modes may be used
*/

int MPI_Bcast(void *buffer, int count, MPI_Datatype datatype, int root, MPI_Comm comm)
{
  PRE_MPI;

  int result = PMPI_Bcast(buffer, count, datatype, root, comm);

  POST_MPI;

  updateCommMatrix(-1, size * count, lat, duration);
  
  return result;
}

int MPI_Scatter(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
                MPI_Comm comm)
{
  int send_size, recv_size;         
  PMPI_Type_size(sendtype, &send_size);   
   PMPI_Type_size(recvtype, &recv_size);         
  int lat = get_lat();    
  HRTimer start = HR::now(); 
 
  int result = PMPI_Scatter(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                            recvtype, root, comm);
  
  HRTimer end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();


  updateCommMatrix(-1, send_size * sendcount + recv_size * recvcount, lat, duration);



  return result;
}

int MPI_Gather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
               void *recvbuf, int recvcount, MPI_Datatype recvtype, int root,
               MPI_Comm comm)
{
  int send_size, recv_size;         
  PMPI_Type_size(sendtype, &send_size);   
   PMPI_Type_size(recvtype, &recv_size);         
  int lat = get_lat();    
  HRTimer start = HR::now(); 

  int result = PMPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                           recvtype, root, comm);
  HRTimer end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();


  // each rank that calls gather will add 1 p2p event to the trace
  updateCommMatrix(-1, send_size * sendcount + recv_size * recvcount, lat, duration);


  return result;
}

int MPI_Allgather(const void *sendbuf, int sendcount, MPI_Datatype sendtype,
                  void *recvbuf, int recvcount, MPI_Datatype recvtype, MPI_Comm comm)
{
   int send_size, recv_size;         
  PMPI_Type_size(sendtype, &send_size);   
   PMPI_Type_size(recvtype, &recv_size);         
  int lat = get_lat();    
  HRTimer start = HR::now(); 


  int result = PMPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                              recvtype, comm);


  HRTimer end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  
  updateCommMatrix(-1, send_size * sendcount + recv_size * recvcount, lat, duration);
  return result;
}

int MPI_Reduce(const void *sendbuf, void *recvbuf, int count, MPI_Datatype datatype,
               MPI_Op op, int root, MPI_Comm comm)
{
  PRE_MPI;
  int result = PMPI_Reduce(sendbuf, recvbuf, count, datatype, op, root, comm);
  POST_MPI;
  updateCommMatrix(-1, size * count, lat, duration);
  return result;
}

int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count, MPI_Datatype datatype,
                  MPI_Op op, MPI_Comm comm)
{
  PRE_MPI;

  int result = PMPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm);

  POST_MPI;
  

  updateCommMatrix(-1, size * count , lat, duration);
  return result;
}
int MPI_Alltoall(const void *sendbuf, int sendcount, MPI_Datatype sendtype, void *recvbuf,
               int recvcount, MPI_Datatype recvtype, MPI_Comm comm) {
  
  int send_size, recv_size;         
  PMPI_Type_size(sendtype, &send_size);   
   PMPI_Type_size(recvtype, &recv_size);         
  int lat = get_lat();    
  HRTimer start = HR::now(); 

  int result = PMPI_Alltoall(sendbuf, sendcount, sendtype, recvbuf, recvcount,
                           recvtype, comm);


  HRTimer end = HR::now();
  duration = (long long int)duration_cast<microseconds>(end - start).count();
  

  updateCommMatrix(-1, send_size * sendcount + recv_size * recvcount, lat, duration);

  return result;
}

int MPI_Finalize()
{
   PAPI_stop(EventSet, values);
    fclose(cptr);

  for(auto line:trace){
    int i=0;
    for(i=0;i<line_size;i++){
      fprintf(fptr, "%lld,",line[i]);
    }
    
    fprintf(fptr, "%lld\n", line[i]);
  }
  fclose(fptr);
  
  return PMPI_Finalize();
}


