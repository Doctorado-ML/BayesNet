if(ENABLE_TESTING)
    include_directories(
        ${BayesNet_SOURCE_DIR}
        ${CMAKE_BINARY_DIR}/configured_files/include
        ${nlohmann_json_INCLUDE_DIRS}
    )
    file(GLOB_RECURSE BayesNet_SOURCES "${bayesnet_SOURCE_DIR}/bayesnet/*.cc")
    add_executable(TestBayesNet TestBayesNetwork.cc TestBayesNode.cc TestBayesClassifier.cc TestXSPnDE.cc TestXBA2DE.cc 
        TestBayesModels.cc TestBayesMetrics.cc TestFeatureSelection.cc TestBoostAODE.cc TestXBAODE.cc TestA2DE.cc 
        TestUtils.cc TestBayesEnsemble.cc TestModulesVersions.cc TestBoostA2DE.cc TestMST.cc TestXSPODE.cc TestXA1DE.cc TestXA2DE.cc TestXUnseenValues.cc TestBoostRejected.cc TestBoostSamme.cc TestThreadLimit.cc TestGolden.cc TestAnDEOracle.cc ${BayesNet_SOURCES})
      target_link_libraries(TestBayesNet PRIVATE torch::torch fimdlp::fimdlp Catch2::Catch2WithMain folding::folding)
    add_test(NAME BayesNetworkTest COMMAND TestBayesNet)
    add_test(NAME A2DE COMMAND TestBayesNet "[A2DE]")
    add_test(NAME BoostA2DE COMMAND TestBayesNet "[BoostA2DE]")
    add_test(NAME BoostAODE COMMAND TestBayesNet "[BoostAODE]")
    add_test(NAME XSPODE COMMAND TestBayesNet "[XSPODE]")
    add_test(NAME XSPnDE COMMAND TestBayesNet "[XSPnDE]")
    add_test(NAME XBAODE COMMAND TestBayesNet "[XBAODE]")
    add_test(NAME XBA2DE COMMAND TestBayesNet "[XBA2DE]")
    add_test(NAME XA1DE COMMAND TestBayesNet "[XA1DE]")
    add_test(NAME XA2DE COMMAND TestBayesNet "[XA2DE]")
    add_test(NAME Classifier COMMAND TestBayesNet "[Classifier]")
    add_test(NAME Ensemble COMMAND TestBayesNet "[Ensemble]")
    add_test(NAME FeatureSelection COMMAND TestBayesNet "[FeatureSelection]")
    add_test(NAME Metrics COMMAND TestBayesNet "[Metrics]")
    add_test(NAME Models COMMAND TestBayesNet "[Models]")
    add_test(NAME Modules COMMAND TestBayesNet "[Modules]")
    add_test(NAME Network COMMAND TestBayesNet "[Network]")
    add_test(NAME Node COMMAND TestBayesNet "[Node]")
    add_test(NAME MST COMMAND TestBayesNet "[MST]")
    add_test(NAME Threads COMMAND TestBayesNet "[Threads]")
    add_test(NAME Golden COMMAND TestBayesNet "[Golden]")
    add_test(NAME Oracle COMMAND TestBayesNet "[Oracle]")
endif(ENABLE_TESTING)
