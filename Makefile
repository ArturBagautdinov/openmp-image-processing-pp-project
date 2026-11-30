median_filter: src/median_filter.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -O2 -fopenmp $(LDFLAGS) -o $@ $< $(LDLIBS)
