#include <stdio.h>
#include "results/Portable_Embedded_Filter_Reference.h"
int main(void){
  HitFilterState state;hit_filter_reset(&state);float x;
  while(fread(&x,sizeof(x),1,stdin)==1){
    float y[4];for(int id=0;id<4;++id)y[id]=hit_filter_sample(&state,(HitFilterId)id,x);
    if(fwrite(y,sizeof(float),4,stdout)!=4)return 2;
  }
  fprintf(stderr,"Filter state bytes: %zu\n",sizeof(state));return 0;
}
