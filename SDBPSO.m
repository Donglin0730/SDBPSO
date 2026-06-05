function [return_GlobalBest, return_BestCost] = SDBPSO1(param, model, fobj) 
c = 0; 
d = 1; 
dim = model.dim; 
noP = param.nPop;
wMax = 0.9; 
wMin = 0.4; 
c1 = 2.0; 
c2 = 2.0; 
Vmax = 0.2 * (d - c); 
maxiter = param.MaxIt; 
FEs_Max = param.MaxFES; 
Tlimit = param.timeLimit; 
if isfield(param, 'ControlMode') 
    modeStr = lower(param.ControlMode); 
else 
    modeStr = 'fes'; 
end 
lb = c * ones(1, dim); 
ub = d * ones(1, dim); 
vel = zeros(noP, dim);
pos = initialization(noP, dim, ub, lb); 
pBest = pos; 
pBestScore = inf(noP, 1); 
currCost = inf(noP, 1); 
stallCount = zeros(noP, 1); % Initialize the particle stagnation counter
adaAcc = zeros(noP, dim); % Initialize the dimension-wise historical driving-force accumulator
gBest = zeros(1, dim); 
gBestScore = inf; 
% Record the decoded path information of the global best particle, returned by the fitness function evaluateSolution
gBestStruct = []; 
iterbestnum = []; 
iterbestcost = []; 
iterbestposi = []; 
iterbestsol = []; 
FEs = 0; 
for i = 1:noP  % Initialize particles
    [fit, solStruct] = evaluateSolution(pos(i, :), model, fobj); 
    FEs = FEs + 1; 
    currCost(i) = fit; 
    pBestScore(i) = fit; 
    pBest(i, :) = pos(i, :); 
    if fit < gBestScore 
        gBestScore = fit; 
        gBest = pos(i, :); 
        gBestStruct = solStruct; % Update the global best solution structure
    end 
end 
D0 = computePopulationDiversity(pos);% Calculate the initial population diversity
if D0 < eps 
    D0 = 1; 
end 

tStart = tic; 
vartime = 0; % Initialize the running time

switch modeStr 
    case 'fes' 
        varx = FEs; 
    case 'time' 
        varx = vartime; 
    otherwise 
        error('未知 ControlMode：%s', modeStr); 
end 
% Record results
iterbestnum = [iterbestnum, varx]; 
iterbestcost = [iterbestcost, gBestScore]; 
iterbestposi = [iterbestposi; gBest]; 
iterbestsol = [iterbestsol, gBestStruct]; 
fprintf('SDBPSO | MaxIt=%d | MaxFEs=%d | Tlimit=%ds | Mode=%s\n', maxiter, FEs_Max, Tlimit, upper(modeStr)); 
iter = 0; 
lambdaHistSum = 0; % Initialize the historical sum of the state variable
lambdaHistCnt = 0; % Initialize the historical count of the state variable
while true 
    iter = iter + 1;
    meanPrecond = 0; % Initialize the mean statistic of the preconditioning factor
    meanBal = 0; % Initialize the mean statistic of the balanced-field intensity
    meanStep = 0; % Initialize the mean particle step-size statistic
    switch modeStr% Calculate the normalized progress 
        case 'fes'
            progress = min(FEs / FEs_Max, 1); 
        case 'time' 
            progress = min(vartime / Tlimit, 1); %
    end 

     meanStall = mean(stallCount); % Calculate the average stagnation count of the particle swarm
    S = meanStall / (1 + meanStall); % Calculate the normalized stagnation state variable
    Dpop = computePopulationDiversity(pos); % Calculate the current population diversity
    Dtilde = Dpop / (Dpop + D0 + eps); % Calculate the normalized population diversity
    [supportField, uVec, U, sigmaVec] = computeSupportField(pos, vel, gBest); 
    lambda = (S + (1 - Dtilde) + U) / 3; 
    lambda = min(max(lambda, 0), 1); 
    if lambdaHistCnt > 0 
        lambdaRef = lambdaHistSum / lambdaHistCnt; 
    else 
        lambdaRef = lambda; 
    end 
    triggerFlag = lambda > lambdaRef; 
    wBase = wMin + (wMax - wMin) * (1 - progress); % Calculate the basic inertia weight
    wBase = min(max(wBase, wMin), wMax); 
    eta = (S + (1 - Dtilde)) / 2; 
    eta = min(max(eta, 0), 1); 
    if triggerFlag 
        w = wMin + (wMax - wMin) * (1 - progress) * (1 - eta); % Calculate the state-aware inertia weight
    else
        w = wBase; 
    end 
    w = min(max(w, wMin), wMax); 

   % Calculate the average intensity of the current balanced-field compensation term
    absU = abs(uVec); 
    meanAbsU = mean(absU); 
    qRaw = max(absU - meanAbsU, 0); 
    if sum(qRaw) > eps 
        qVec = qRaw / (sum(qRaw) + eps); 
    else 
        qVec = zeros(1, dim); 
    end 
    if triggerFlag
        balField = lambda * ((ones(noP, 1) * qVec) .* supportField); 
    else 
        balField = zeros(noP, dim); 
    end 
    meanBal = mean(sqrt(sum(balField .^ 2, 2)));

    for i = 1:noP 
        oldPos = pos(i, :); 
        oldVel = vel(i, :); 
        r1 = rand(1, dim); 
        r2 = rand(1, dim); 
        % Calculate the main driving vector of standard PSO
        drive = c1 * r1 .* (pBest(i, :) - oldPos) + c2 * r2 .* (gBest - oldPos);
        adaAcc(i, :) = adaAcc(i, :) + drive .^ 2; % Accumulate the dimension-wise historical driving-force energy of the current particle
        precond = 1 ./ sqrt(adaAcc(i, :) + eps); % Calculate the dimension-wise preconditioning vector
        effDrive = precond .* drive; % Calculate the effective main driving term after dimension-wise preconditioning
        newVel = w * oldVel + effDrive + balField(i, :); % Update the velocity using the inertia term, preconditioned main driving term, and balanced-field compensation term
        newVel = max(min(newVel, Vmax), -Vmax); 

        newPos = oldPos + newVel; 
        newPos = max(min(newPos, d), c); 

        [fit, solStruct] = evaluateSolution(newPos, model, fobj); 
        FEs = FEs + 1; 
        pos(i, :) = newPos; 
        vel(i, :) = newVel; 
        currCost(i) = fit; 
        %Update Stall Count
        if fit < pBestScore(i) 
            pBestScore(i) = fit; 
            pBest(i, :) = newPos; 
            stallCount(i) = 0; 
        else 
            stallCount(i) = stallCount(i) + 1; 
        end 
        if fit < gBestScore 
            gBestScore = fit; 
            gBest = newPos; 
            gBestStruct = solStruct; 
        end 
        meanPrecond = meanPrecond + mean(precond); % Cumulative Mean of Precondition Factors
        meanStep = meanStep + norm(newPos - oldPos); % Accumulated particle movement step
    end 

    elapsed = toc(tStart); 
    vartime = elapsed; 
    switch modeStr 
        case 'fes'
            varx = FEs;
        case 'time' 
            varx = vartime; 
    end 
    meanPrecond = meanPrecond / noP;
    meanStep = meanStep / noP; 
    activeDims = sum(qVec > 0); 
    iterbestnum = [iterbestnum, varx]; 
    iterbestcost = [iterbestcost, gBestScore];
    iterbestposi = [iterbestposi; gBest]; 
    iterbestsol = [iterbestsol, gBestStruct]; 
    lambdaHistSum = lambdaHistSum + lambda; 
    lambdaHistCnt = lambdaHistCnt + 1; 
    stopFlag = false; 
    switch modeStr 
        case 'fes' 
            stopFlag = FEs >= FEs_Max; 
        case 'time' 
            stopFlag = elapsed >= Tlimit; 
    end 
    if stopFlag || iter >= maxiter 
        fprintf('停止：%s = %.3f\n', upper(modeStr), varx); 
        break; 
    end 
end 
return_BestCost = gBestScore; 
return_GlobalBest.iterbestcost = iterbestcost; 
return_GlobalBest.iterbestsol = iterbestsol; 
return_GlobalBest.iterbestposi = iterbestposi; 
return_GlobalBest.iterbestnum = iterbestnum; 
end 

function Dpop = computePopulationDiversity(pos) % Calculate population diversity
[nPop, dim] = size(pos); 
if nPop <= 1
    Dpop = 0; 
    return; 
end 
center = mean(pos, 1); 
distVec = sqrt(sum((pos - center) .^ 2, 2)); 
Dpop = mean(distVec) / max(sqrt(dim), eps); 
end 

function [B, uVec, U, sigmaVec] = computeSupportField(pos, vel, gBest) % Calculate sparse balanced field function
[nPop, dim] = size(pos); 
B = zeros(nPop, dim);
uVec = zeros(1, dim); 
sigmaVec = zeros(1, dim); 
for j = 1:dim 
    xj = pos(:, j); 
    vj = vel(:, j); 
    nPlus = sum(xj > gBest(j)); 
    nMinus = sum(xj < gBest(j)); 
    uVec(j) = (nMinus - nPlus) / max(nPop, 1); 
    sigmaj = std(xj) + mean(abs(vj)) + eps; 
    sigmaVec(j) = sigmaj; 
    B(:, j) = uVec(j) * sigmaj .* exp(-abs(xj - gBest(j)) / sigmaj); 
end 
U = mean(abs(uVec));% Calculate average support imbalance
end 