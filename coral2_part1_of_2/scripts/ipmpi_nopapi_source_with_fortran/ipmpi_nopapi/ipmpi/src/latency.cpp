#include"include/latency.h"


typedef struct line{
	int c[16];
} L;
struct timespec start, finish, delta;
extern L* arr;
extern int N = 200000;


void init_lat(int rank){
  int a[16]; 
	L line;
	for (int i=0;i<16;i++){
		line.c[i]=1;
	}
  arr = (L*)malloc(sizeof(L) * N);
  for(int i=0;i<N;i++){
		arr[i] = line;
	}

}

long long int get_lat(){
  int sum=0, pointer, iter=100, diff;
  L x; int x_= 0;
  for(int i=0;i < iter; i++){
			pointer = rand() % (N-1) + 1;
			clock_gettime(CLOCK_REALTIME, &start);
			x = arr[pointer];                               
			clock_gettime(CLOCK_REALTIME, &finish);
			x_ += x.c[8];
			diff= (int)BILLION * (finish.tv_sec - start.tv_sec) + finish.tv_nsec - start.tv_nsec;
			//printf("elapsed process CPU time = %d nanoseconds\n", diff[i]);
			sum+=diff;
		}
    return (long long int)sum/iter;
}